#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fast_state.hpp"
#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72 {

namespace eval_detail {
inline constexpr std::uint32_t kExplicitDepth = 1U << 0U;
inline constexpr std::uint32_t kExplicitTau = 1U << 1U;
inline constexpr std::uint32_t kExplicitOorasuTau = 1U << 2U;
inline constexpr std::uint32_t kExplicitSpartaGuard = 1U << 3U;
inline constexpr std::uint32_t kExplicitSpartaZ = 1U << 4U;
inline constexpr std::uint32_t kExplicitScreenWorlds = 1U << 5U;
inline constexpr std::uint32_t kExplicitConfirmWorlds = 1U << 6U;
inline constexpr std::uint32_t kExplicitPolicyPortfolio = 1U << 7U;

thread_local std::uint32_t g_cli_explicit_search_flags = 0U;

std::uint32_t swap_cli_explicit_search_flags(std::uint32_t mask) noexcept;

std::uint32_t swap_cli_explicit_search_flags(std::uint32_t mask) noexcept {
    const std::uint32_t prev = g_cli_explicit_search_flags;
    g_cli_explicit_search_flags = mask;
    return prev;
}

void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
);
}  // namespace eval_detail

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;

// Canonical per-slot RNG key (Audit E-01): binds each game to (base_seed, quad_1based,
// hero_seat, direction) so temp > 0 stochastic evals are strictly invariant to wave size,
// continuous refill scheduling, and active-lane compaction.
inline U64 eval_slot_rng_key(
    U64 base_seed,
    int quad_1based,
    int hero_seat,
    bool swap_seats
) noexcept {
    const U64 tag = (static_cast<U64>(static_cast<U32>(quad_1based)) << 3U) |
        (static_cast<U64>(hero_seat & 3) << 1U) | (swap_seats ? 1ULL : 0ULL);
    return mahcu::mix_u64(base_seed ^ mahcu::mix_u64(tag ^ 0xA511E9B372E01ULL));
}

enum EvalCombatSlot : int {
    kCombatKyokus = 0,
    kCombatWins = 1,
    kCombatTsumos = 2,
    kCombatDealins = 3,
    kCombatRiichis = 4,
    kCombatCalls = 5,
    kCombatDamaWins = 6,
    kCombatWinPtsSum = 7,
    kCombatDealinPtsSum = 8,
    kCombatOorasu4thWins = 9,
    kCombatCertBottomWins = 10,
    kCombatS1_2nd = 11,
    kCombatS1_2ndTo4th = 12,
    kCombatS4_4th = 13,
    kCombatS4_4thEscape = 14,
    kEvalCombatSlots = 15,
};

constexpr std::uint16_t kHfSeenS1 = 0x0010U;
constexpr std::uint16_t kHfSeenS4 = 0x1000U;

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

struct EvalAgariCert0PlyArgs {
    const std::uint16_t* tok72_compact = nullptr;  // [B, 39, 128] BF16 bit patterns
    const std::int8_t* desc_compact = nullptr;  // [TC, 16]
    const U32* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    float* logits_io = nullptr;  // [TC]
    int active_n = 0;
};

// Zero-spill 0-ply RC-7 AgariOrder.CERTIFIED clamp (1 warp/slot, <3 us, STACK: 0).
// Exact match to search_opd_tpu.py:114-130:
//   - cb_tsumo = tok[38, 114] > 0.5F (exact 32-bit ura-DP CertBottom Tsumo)
//   - cb_ron   = (tok[38, 116] > 0.5F) && !(tok[34, 94] > 0.5F) && !(tok[38, 17] > 0.5F)
//                (strictly non-Riichi & non-Haitei still-4th-ends Ron; NEVER masks Riichi Ron!)
//   - ct       = tok[38, 115] > 0.5F (guaranteed 1st-place CertTop win)
// Safety-guarded so an empty/illegal action mask can NEVER occur!
__global__ void __launch_bounds__(128, 6) v72_eval_apply_agari_cert_0ply_kernel(
    EvalAgariCert0PlyArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    if (slot >= a.active_n) {
        return;
    }
    const int lc = static_cast<int>(a.lc[slot]);
    if (lc < 2) {
        return;
    }
    const Sz slot_base = static_cast<Sz>(slot) * static_cast<Sz>(kV72PublicWireFloats);
    const Sz m38 = slot_base + 38U * static_cast<Sz>(kV72PublicWireWidth);
    const Sz s34 = slot_base + 34U * static_cast<Sz>(kV72PublicWireWidth);
    auto bf_at = [&](Sz idx) noexcept -> float {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(a.tok72_compact + idx);
        return __bfloat162float(b);
    };
    const bool cb_tsumo = (bf_at(m38 + 114U) > 0.5F);
    const bool still_4th = (bf_at(m38 + 116U) > 0.5F);
    const bool hero_riichi = (bf_at(s34 + 94U) > 0.5F);
    const bool is_haitei = (bf_at(m38 + 17U) > 0.5F);
    const bool cb_ron = still_4th && !hero_riichi && !is_haitei;
    const bool ct = (bf_at(m38 + 115U) > 0.5F);
    if (!cb_tsumo && !cb_ron && !ct) {
        return;
    }

    const U32 off = a.offsets[slot];
    U32 any_ct_l = 0U;
    U32 any_cb_l = 0U;
    U32 any_non_cb_l = 0U;
    for (int k = lane; k < lc; k += 32) {
        const int kind = static_cast<int>(
            a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
        );
        const bool is_tsumo = (kind == mahcu::token_wire_detail::kKindTsumo);
        const bool is_ron = (kind == mahcu::token_wire_detail::kKindRon);
        const bool is_cb = (cb_tsumo && is_tsumo) || (cb_ron && is_ron);
        const bool is_ct = ct && (is_tsumo || is_ron);
        if (is_ct) {
            any_ct_l = 1U;
        }
        if (is_cb) {
            any_cb_l = 1U;
        } else {
            any_non_cb_l = 1U;
        }
    }
    const bool has_ct = (__ballot_sync(kFullMask, any_ct_l != 0U) != 0U);
    const bool has_cb = (__ballot_sync(kFullMask, any_cb_l != 0U) != 0U);
    const bool has_non_cb = (__ballot_sync(kFullMask, any_non_cb_l != 0U) != 0U);

    constexpr float kMaskNegInf = -1.0e20F;
    if (has_ct) {
        for (int k = lane; k < lc; k += 32) {
            const int kind = static_cast<int>(
                a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
            );
            const bool is_ct = (kind == mahcu::token_wire_detail::kKindTsumo) ||
                (kind == mahcu::token_wire_detail::kKindRon);
            if (!is_ct) {
                a.logits_io[off + static_cast<U32>(k)] = kMaskNegInf;
            }
        }
    } else if (has_cb && has_non_cb) {
        for (int k = lane; k < lc; k += 32) {
            const int kind = static_cast<int>(
                a.desc_compact[(static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U + 1U]
            );
            const bool is_cb = (cb_tsumo && kind == mahcu::token_wire_detail::kKindTsumo) ||
                (cb_ron && kind == mahcu::token_wire_detail::kKindRon);
            if (is_cb) {
                a.logits_io[off + static_cast<U32>(k)] = kMaskNegInf;
            }
        }
    }
}

bool parse_meta_bool(const std::string& raw, bool& out) noexcept {
    std::string v = raw;
    for (char& ch : v) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (v == "1" || v == "true" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

// Auto-read Hydra3 v7.2 / v7.3-Mini (+7.4) architecture flags from safetensors __metadata__
// (with tensor presence/shape fallbacks) BEFORE allocate_and_init() so 5m / 5m_clean / 4m / 6m
// and wire-v7 checkpoints load seamlessly without manual CLI flags.
void apply_v72_safetensors_meta(const std::string& ckpt, V72ModelConfig& cfg) {
    if (ckpt.empty() || ckpt == "__synthetic__") {
        return;
    }
    const hydra3::SafeTensorsFile st(ckpt);
    const auto& md = st.metadata();
    auto find_bool = [&](const char* k1, const char* k2, bool& dst) {
        auto it = md.find(k1);
        if (it == md.end() && k2 != nullptr) {
            it = md.find(k2);
        }
        if (it != md.end()) {
            bool b = dst;
            if (parse_meta_bool(it->second, b)) {
                dst = b;
            }
        }
    };
    if (const auto it = md.find("wire_version"); it != md.end() && !it->second.empty()) {
        cfg.wire_version = std::stoi(it->second);
    }
    if (st.has_tensor("stem.w_ext") || st.has_tensor("scorer.w_cand_feat")) {
        cfg.wire_version = std::max(cfg.wire_version, 7);
    }
    if (const auto it = md.find("max_events"); it != md.end() && !it->second.empty()) {
        cfg.max_events = std::stoi(it->second);
    } else if (cfg.wire_version >= 7) {
        cfg.max_events = kV73MaxEvents;
    }
    find_bool("enable_event_gru", nullptr, cfg.enable_event_gru);
    if (md.find("enable_event_gru") == md.end() && !st.has_tensor("event_gru.emb_table")) {
        cfg.enable_event_gru = false;
    }
    find_bool("directed_graph_bias", nullptr, cfg.directed_graph_bias);
    if (st.has_tensor("layers.0.b_graph")) {
        const auto& sh = st.info("layers.0.b_graph").shape;
        if (sh.size() == 2U) {
            if (sh[1] == static_cast<Sz>(kV73GraphEdgeTypesDirected)) {
                cfg.directed_graph_bias = true;
            } else if (sh[1] == static_cast<Sz>(kV72GraphEdgeTypes)) {
                cfg.directed_graph_bias = false;
            }
        }
    }
    find_bool("enable_s3_equiv", "s3_equiv", cfg.enable_s3_equiv);
    find_bool("privq_factorization_a", nullptr, cfg.privq_factorization_a);
    if (st.has_tensor("attnres.q.0")) {
        cfg.enable_attn_res = true;
    } else if (md.find("enable_attn_res") == md.end()) {
        cfg.enable_attn_res = false;
    } else {
        find_bool("enable_attn_res", nullptr, cfg.enable_attn_res);
    }
    if (!cfg.is_priv_qcritic) {
        find_bool("enable_cand_direct", "cand_direct", cfg.enable_cand_direct);
        if (st.has_tensor("scorer.w_cand_direct")) {
            cfg.enable_cand_direct = true;
        }
        find_bool("enable_cand_target", nullptr, cfg.enable_cand_target);
        if (st.has_tensor("cand_target.w")) {
            cfg.enable_cand_target = true;
        }
        find_bool("enable_reading_heads", nullptr, cfg.enable_reading_heads);
        if (st.has_tensor("reading.w_opp_seat")) {
            cfg.enable_reading_heads = true;
        }
    }
}

struct EvalCompactActiveArgs {
    const std::uint8_t* cand_lane_mask = nullptr;
    const std::uint8_t* opp_lane_mask = nullptr;
    int* cand_active_lanes = nullptr;
    U32* d_cand_active_cnt = nullptr;
    int* opp_active_lanes = nullptr;
    U32* d_opp_active_cnt = nullptr;
    int games = 0;
    int fuse_mirror = 0;  // 1 => merge cand+opp active lanes into cand_active_lanes (opp_cnt=0)
};

// Deterministic 1-CTA ascending-order lane compaction (Fix 0.1, <1.5 us for B<=4096, STACK: 0).
__global__ void __launch_bounds__(256, 1) v72_eval_compact_active_lanes_kernel(
    EvalCompactActiveArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    __shared__ U32 s_cw[8];
    __shared__ U32 s_ow[8];
    __shared__ U32 s_cbase;
    __shared__ U32 s_obase;
    if (tid == 0) {
        s_cbase = 0U;
        s_obase = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.games; base += 256) {
        const int g = base + tid;
        bool c_ok = false;
        bool o_ok = false;
        if (g < a.games) {
            const bool cm = (a.cand_lane_mask[g] != 0U);
            const bool om = (a.opp_lane_mask[g] != 0U);
            if (a.fuse_mirror != 0) {
                c_ok = cm || om;
            } else {
                c_ok = cm;
                o_ok = om;
            }
        }
        const U32 mc = __ballot_sync(kFullMask, c_ok);
        const U32 mo = __ballot_sync(kFullMask, o_ok);
        if (lane == 0) {
            s_cw[warp] = static_cast<U32>(__popc(mc));
            s_ow[warp] = static_cast<U32>(__popc(mo));
        }
        __syncthreads();
        if (tid == 0) {
            U32 rc = s_cbase;
            U32 ro = s_obase;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const U32 cc = s_cw[w];
                const U32 oo = s_ow[w];
                s_cw[w] = rc;
                s_ow[w] = ro;
                rc += cc;
                ro += oo;
            }
            s_cbase = rc;
            s_obase = ro;
        }
        __syncthreads();
        if (c_ok && a.cand_active_lanes != nullptr) {
            const U32 slot = s_cw[warp] + static_cast<U32>(__popc(mc & lt_mask));
            a.cand_active_lanes[slot] = g;
        }
        if (o_ok && a.opp_active_lanes != nullptr) {
            const U32 slot = s_ow[warp] + static_cast<U32>(__popc(mo & lt_mask));
            a.opp_active_lanes[slot] = g;
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (a.d_cand_active_cnt != nullptr) {
            *a.d_cand_active_cnt = s_cbase;
        }
        if (a.d_opp_active_cnt != nullptr) {
            *a.d_opp_active_cnt = s_obase;
        }
    }
}

struct EvalCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    std::int8_t* compact_desc = nullptr;
    const std::uint16_t* dense_cand_feat = nullptr;  // optional [B, kMaxActV71, 16] (wire v7)
    std::uint16_t* compact_cand_feat = nullptr;  // optional [cap_cands, 16] (wire v7)
    uint4* slot_masks = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    const int* active_lanes = nullptr;
    const U32* d_active_count = nullptr;
    U32* d_total_cands = nullptr;
    int games = 0;
    int pad_slots = 0;
    U32 cap_cands = 0U;
};

// Stage 1: per-slot legal-action bitmask & count (zero atomics, deterministic!).
__global__ void __launch_bounds__(128, 6) v72_eval_count_desc_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    if (slot >= n_lim) {
        return;
    }
    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;

    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    if (lane == 0) {
        const U32 lc = c[0] + c[1] + c[2] + c[3];
        a.slot_masks[slot] = make_uint4(m[0], m[1], m[2], m[3]);
        a.lc_out[slot] = static_cast<std::uint8_t>(lc);
        if (a.lc_full_out != nullptr) {
            a.lc_full_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
}

// Stage 2: deterministic 1-CTA ascending exclusive prefix scan of lc_out -> offsets_out,
// and zeroes padded tail slots [n_lim .. pad_slots) for bucketed Hopper forward!
__global__ void __launch_bounds__(256, 1) v72_eval_scan_offsets_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    __shared__ U32 s_wsum[8];
    __shared__ U32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < n_lim; base += 256) {
        const int slot = base + tid;
        const U32 lc = (slot < n_lim) ? static_cast<U32>(a.lc_out[slot]) : 0U;
        U32 incl = lc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const U32 up = __shfl_up_sync(kFullMask, incl, off);
            if (lane >= off) {
                incl += up;
            }
        }
        if (lane == 31) {
            s_wsum[warp] = incl;
        }
        __syncthreads();
        if (tid == 0) {
            U32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const U32 s = s_wsum[w];
                s_wsum[w] = run;
                run += s;
            }
            s_base = run;
        }
        __syncthreads();
        if (slot < n_lim) {
            const U32 off = s_wsum[warp] + (incl - lc);
            if (off + lc > a.cap_cands) {
                a.lc_out[slot] = 0U;
                a.offsets_out[slot] = 0U;
                if (a.lc_full_out != nullptr) {
                    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;
                    a.lc_full_out[g] = 0U;
                }
            } else {
                a.offsets_out[slot] = off;
            }
        }
        __syncthreads();
    }
    for (int slot = n_lim + tid; slot < a.pad_slots; slot += 256) {
        a.lc_out[slot] = 0U;
        a.offsets_out[slot] = 0U;
    }
    if (tid == 0 && a.d_total_cands != nullptr) {
        *a.d_total_cands = (s_base <= a.cap_cands) ? s_base : a.cap_cands;
    }
}

// Stage 3: compact legal descriptors in exact ascending (slot, act) order!
__global__ void __launch_bounds__(128, 6) v72_eval_compact_desc_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    if (slot >= n_lim) {
        return;
    }
    const U32 lc = static_cast<U32>(a.lc_out[slot]);
    if (lc == 0U) {
        return;
    }
    const U32 base = a.offsets_out[slot];
    const uint4 mv = a.slot_masks[slot];
    const U32 m[4] = {mv.x, mv.y, mv.z, mv.w};
    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    const auto* src_cf4 = copy_cf
        ? reinterpret_cast<const uint4*>(
              a.dense_cand_feat +
              static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * static_cast<Sz>(kV73CandFeatCols)
          )
        : nullptr;
    auto* dst_cf4 = copy_cf ? reinterpret_cast<uint4*>(a.compact_cand_feat) : nullptr;
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                dst_cf4[static_cast<Sz>(idx) * 2U + 0U] = src_cf4[static_cast<Sz>(act) * 2U + 0U];
                dst_cf4[static_cast<Sz>(idx) * 2U + 1U] = src_cf4[static_cast<Sz>(act) * 2U + 1U];
            }
        }
        prefix += static_cast<U32>(__popc(m[p]));
    }
}

struct EvalGatherTokArgs {
    const int* active_lanes = nullptr;
    int active_n = 0;
    int padded_n = 0;
    const std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32_compact = nullptr;
    const std::uint16_t* tok72_bf16 = nullptr;
    std::uint16_t* tok72_compact = nullptr;
    const std::uint16_t* tok_ext_bf16 = nullptr;
    std::uint16_t* tok_ext_compact = nullptr;
    const U32* events_u32 = nullptr;
    U32* events_compact = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
    const U64* lane_rng_keys = nullptr;
    const mahcu::u32* fast_hot = nullptr;
    U64* slot_rng_keys_compact = nullptr;
    U32* slot_rng_steps_compact = nullptr;
    int max_events = kV72MaxEvents;
};

__global__ void __launch_bounds__(256, 4) v72_eval_gather_hydra_tok_kernel(EvalGatherTokArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.padded_n) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (slot >= a.active_n) {
        if (a.tok72_compact != nullptr) {
            constexpr Sz kTok72U4 = static_cast<Sz>(kV72PublicWireFloats) / 8U;
            auto* dst =
                reinterpret_cast<uint4*>(a.tok72_compact) + static_cast<Sz>(slot) * kTok72U4;
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (Sz i = static_cast<Sz>(tid); i < kTok72U4; i += 256U) {
                dst[i] = z4;
            }
        }
        if (a.tok_ext_compact != nullptr) {
            constexpr Sz kExtU4 = static_cast<Sz>(kV72SeqLen * kV73TokExtCols) / 8U;
            auto* dst =
                reinterpret_cast<uint4*>(a.tok_ext_compact) + static_cast<Sz>(slot) * kExtU4;
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (Sz i = static_cast<Sz>(tid); i < kExtU4; i += 256U) {
                dst[i] = z4;
            }
        }
        if (a.event_lens_compact != nullptr && tid == 0) {
            a.event_lens_compact[slot] = 0;
        }
        if (a.slot_rng_keys_compact != nullptr && tid == 0) {
            a.slot_rng_keys_compact[slot] = 0ULL;
        }
        if (a.slot_rng_steps_compact != nullptr && tid == 0) {
            a.slot_rng_steps_compact[slot] = 0U;
        }
        return;
    }
    const int g = a.active_lanes[slot];
    if (a.tok71_f32_compact != nullptr) {
        constexpr Sz kTok71Elems = 39U * 64U;
        const std::uint16_t* src = a.tok71_bf16 + static_cast<Sz>(g) * kTok71Elems;
        float* dst = a.tok71_f32_compact + static_cast<Sz>(slot) * kTok71Elems;
        for (Sz i = static_cast<Sz>(tid) * 8U; i < kTok71Elems; i += 256U * 8U) {
            const uint4 u = *reinterpret_cast<const uint4*>(src + i);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<U32*>(&b0) = u.x;
            *reinterpret_cast<U32*>(&b1) = u.y;
            *reinterpret_cast<U32*>(&b2) = u.z;
            *reinterpret_cast<U32*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(dst + i + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
    if (a.tok72_compact != nullptr) {
        constexpr Sz kTok72U4 = static_cast<Sz>(kV72PublicWireFloats) / 8U;
        const auto* src =
            reinterpret_cast<const uint4*>(a.tok72_bf16) + static_cast<Sz>(g) * kTok72U4;
        auto* dst = reinterpret_cast<uint4*>(a.tok72_compact) + static_cast<Sz>(slot) * kTok72U4;
        for (Sz i = static_cast<Sz>(tid); i < kTok72U4; i += 256U) {
            dst[i] = src[i];
        }
    }
    if (a.tok_ext_compact != nullptr && a.tok_ext_bf16 != nullptr) {
        constexpr Sz kExtU4 = static_cast<Sz>(kV72SeqLen * kV73TokExtCols) / 8U;
        const auto* src =
            reinterpret_cast<const uint4*>(a.tok_ext_bf16) + static_cast<Sz>(g) * kExtU4;
        auto* dst = reinterpret_cast<uint4*>(a.tok_ext_compact) + static_cast<Sz>(slot) * kExtU4;
        for (Sz i = static_cast<Sz>(tid); i < kExtU4; i += 256U) {
            dst[i] = src[i];
        }
    }
    if (a.events_compact != nullptr) {
        const int max_ev = (a.max_events > 0) ? a.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        for (int i = tid; i < max_ev; i += 256) {
            a.events_compact[static_cast<Sz>(slot) * ev_s + static_cast<Sz>(i)] =
                a.events_u32[static_cast<Sz>(g) * ev_s + static_cast<Sz>(i)];
        }
    }
    if (a.event_lens_compact != nullptr && tid == 0) {
        a.event_lens_compact[slot] = a.event_lens[g];
    }
    if (a.slot_rng_keys_compact != nullptr && a.lane_rng_keys != nullptr && tid == 0) {
        a.slot_rng_keys_compact[slot] = a.lane_rng_keys[g];
    }
    if (a.slot_rng_steps_compact != nullptr && a.fast_hot != nullptr && tid == 0) {
        a.slot_rng_steps_compact[slot] =
            a.fast_hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kStepCount)];
    }
}

__global__ void __launch_bounds__(256, 4) v72_eval_scatter_actions_kernel(
    const int* active_lanes,
    const std::int32_t* compact_act,
    std::int32_t* full_act,
    std::int32_t* full_act_mirror,
    int active_n
) {
    const int slot = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (slot < active_n) {
        const int g = active_lanes[slot];
        const std::int32_t act = compact_act[slot];
        full_act[g] = act;
        if (full_act_mirror != nullptr) {
            full_act_mirror[g] = act;
        }
    }
}

struct alignas(16) EvalCompletedRecord {
    int lane = 0;
    std::int32_t final_score = 0;
    std::uint8_t final_rank = 0U;
    std::uint8_t pad[3] = {0U, 0U, 0U};
    float aivat_accum[mahcu::kAivatChannels] = {};
};

struct EvalRefillArgs {
    const int* refill_lanes = nullptr;
    const U64* refill_seeds = nullptr;
    const U64* refill_rng_keys = nullptr;
    const std::uint8_t* refill_swap = nullptr;
    int n_refill = 0;
    U64* lane_seeds = nullptr;
    U64* lane_rng_keys = nullptr;
    std::uint8_t* lane_swap = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    int* cold_queue = nullptr;
    U32* cold_count = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
};

__global__ void __launch_bounds__(256, 4) v72_eval_prepare_refill_kernel(EvalRefillArgs a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i == 0 && a.cold_count != nullptr) {
        *a.cold_count = static_cast<U32>(a.n_refill);
    }
    if (i >= a.n_refill) {
        return;
    }
    const int g = a.refill_lanes[i];
    a.lane_seeds[g] = a.refill_seeds[i];
    if (a.lane_rng_keys != nullptr && a.refill_rng_keys != nullptr) {
        a.lane_rng_keys[g] = a.refill_rng_keys[i];
    }
    if (a.lane_swap != nullptr && a.refill_swap != nullptr) {
        a.lane_swap[g] = a.refill_swap[i];
    }
    a.latched_done[g] = 0U;
    if (a.lane_hanchan_flags != nullptr) {
        a.lane_hanchan_flags[g] = 0U;
    }
    a.cold_queue[i] = g;
    if (a.aivat_states != nullptr) {
        mahcu::AivatLaneState& st = a.aivat_states[g];
        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
            st.accum[c] = 0.0F;
        }
        st.last_deal_key = 0xFFFFFFFFU;
        st.last_draw_key = 0xFFFFFFFFU;
        st.last_ura_deal_key = 0xFFFFFFFFU;
        st.last_n_kan_doras = 0U;
        st.hero_seat = static_cast<std::uint8_t>(g & 3);
        st.pad0 = 0U;
        st.pad1 = 0U;
    }
}

struct EvalMergeLatchArgs {
    const mahcu::LaneRolloutMeta* meta = nullptr;
    const mahcu::u32* hot = nullptr;
    const std::uint8_t* lane_swap = nullptr;
    std::int32_t* cand_act = nullptr;
    std::int32_t* opp_act = nullptr;
    std::int32_t* merged_act = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint8_t* final_rank = nullptr;
    std::int32_t* final_score = nullptr;
    U32* d_done_count = nullptr;
    const std::int32_t* event_lens = nullptr;
    U32* d_max_evlen = nullptr;
    std::uint8_t* cand_lane_mask = nullptr;
    std::uint8_t* opp_lane_mask = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    const mahcu::AivatLaneState* aivat_states = nullptr;
    EvalCompletedRecord* done_records = nullptr;
    U32* d_pending_done_cnt = nullptr;
    uint2* pre_flags_out = nullptr;
    int games = 0;
    int swap_seats = 0;  // 0 => 1v3 (cand at g&3); 1 => 3v1 (opp at g&3, cand at other 3)
};

__global__ void __launch_bounds__(256, 4) v72_eval_merge_actions_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(a.meta[g].current_player) & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const bool is_cand_turn = ((cur == hero_seat) != sw);
    a.merged_act[g] = is_cand_turn ? a.cand_act[g] : a.opp_act[g];
}

__global__ void __launch_bounds__(256, 4) v72_eval_latch_outcomes_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    bool is_done = (a.latched_done[g] != 0U);
    const mahcu::LaneRolloutMeta& m = a.meta[g];
    if (!is_done && m.done != 0U) {
        const int hero = g & 3;
        const int hs = m.scores[hero];
        const int hw = static_cast<int>(m.init_wind[hero]);
        int rk = 0;
        for (int p = 0; p < 4; ++p) {
            if (p == hero) {
                continue;
            }
            if (m.scores[p] > hs || (m.scores[p] == hs && static_cast<int>(m.init_wind[p]) < hw)) {
                ++rk;
            }
        }
        a.final_rank[g] = static_cast<std::uint8_t>(rk);
        // MahCu scores are stored in hundreds of points (kStartingScore = 250 -> 25,000 pts).
        a.final_score[g] = hs * 100;
        a.latched_done[g] = 1U;
        if (a.done_records != nullptr && a.d_pending_done_cnt != nullptr) {
            const U32 pos = atomicAdd(a.d_pending_done_cnt, 1U);
            EvalCompletedRecord& rec = a.done_records[pos];
            rec.lane = g;
            rec.final_score = hs * 100;
            rec.final_rank = static_cast<std::uint8_t>(rk);
            rec.pad[0] = 0U;
            rec.pad[1] = 0U;
            rec.pad[2] = 0U;
            if (a.aivat_states != nullptr) {
                const float* src_cv = a.aivat_states[g].accum;
                for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                    rec.aivat_accum[c] = src_cv[c];
                }
            }
        }
        is_done = true;
    }
    if (is_done) {
        atomicAdd(a.d_done_count, 1U);
        if (a.cand_lane_mask != nullptr) {
            a.cand_lane_mask[g] = 0U;
        }
        if (a.opp_lane_mask != nullptr) {
            a.opp_lane_mask[g] = 0U;
        }
        return;
    }
    if (a.event_lens != nullptr && a.d_max_evlen != nullptr) {
        const int el = a.event_lens[g];
        if (el > 0) {
            atomicMax(a.d_max_evlen, static_cast<U32>(el));
        }
    }
    // Snapshot pre-step hot flags before single-legal-action bypass so post-step combat telemetry
    // sees exact concealed/riichi/pending-ron state on every stepped lane (including bypassed turns).
    if (a.pre_flags_out != nullptr && a.hot != nullptr) {
        const U32 f0 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kFlags0)];
        const U32 f1 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kFlags1)];
        a.pre_flags_out[g] = make_uint2(f0, f1);
    }
    // Zero-cost single-legal-action bypass (post-Riichi forced tsumogiri, kActionDummy, etc.):
    // skips feature extraction and neural inference on ~25-35% of turns with exact bit-parity!
    if (a.hot != nullptr && a.cand_act != nullptr && a.opp_act != nullptr) {
        const U32 em0 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask0)];
        const U32 em1 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask1)];
        const U32 em2 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask2)];
        const int n_leg = __popc(em0) + __popc(em1) + __popc(em2);
        // Guard against fused-riichi bit 72 (always has >=2 legal actions in practice).
        if (n_leg == 1 && ((em2 & (1U << 8U)) == 0U)) {
            int only_act = 0;
            if (em0 != 0U) {
                only_act = __ffs(static_cast<int>(em0)) - 1;
            } else if (em1 != 0U) {
                only_act = 32 + __ffs(static_cast<int>(em1)) - 1;
            } else {
                only_act = 64 + __ffs(static_cast<int>(em2)) - 1;
            }
            a.cand_act[g] = only_act;
            a.opp_act[g] = only_act;
            if (a.cand_lane_mask != nullptr) {
                a.cand_lane_mask[g] = 0U;
            }
            if (a.opp_lane_mask != nullptr) {
                a.opp_lane_mask[g] = 0U;
            }
            if (a.lc_full_out != nullptr) {
                a.lc_full_out[g] = 1U;
            }
            return;
        }
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(m.current_player) & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const bool is_cand_turn = ((cur == hero_seat) != sw);
    if (a.cand_lane_mask != nullptr) {
        a.cand_lane_mask[g] = is_cand_turn ? 1U : 0U;
    }
    if (a.opp_lane_mask != nullptr) {
        a.opp_lane_mask[g] = is_cand_turn ? 0U : 1U;
    }
}

struct EvalCombatArgs {
    const mahcu::LaneRolloutMeta* pre_meta = nullptr;
    const uint2* pre_flags = nullptr;
    const std::int32_t* merged_act = nullptr;
    const std::uint8_t* latched_done = nullptr;
    const std::uint8_t* lane_swap = nullptr;
    const mahcu::u32* post_hot = nullptr;
    const mahcu::fast::ColdMeta* post_cold = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    unsigned long long* combat_out = nullptr;
    int active_games = 0;
    int swap_seats = 0;
};

__device__ __forceinline__ int eval_rank_of_meta(
    const mahcu::LaneRolloutMeta& m,
    int target
) noexcept {
    const int st = m.scores[target];
    const int wt = static_cast<int>(m.init_wind[target]);
    int rk = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q != target &&
            (m.scores[q] > st || (m.scores[q] == st && static_cast<int>(m.init_wind[q]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

__device__ __forceinline__ int eval_rank_of_cold(
    const mahcu::fast::ColdMeta& cm,
    int target
) noexcept {
    const int st = cm.score[target];
    const int wt = static_cast<int>(cm.init_wind[target]);
    int rk = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q != target &&
            (cm.score[q] > st || (cm.score[q] == st && static_cast<int>(cm.init_wind[q]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

// Zero-spill post-step combat & Oorasu telemetry accumulator (STACK: 0).
// Early-exits on ~98% of ticks where no kyoku ends; updates global U64 counters on kyoku/hanchan
// boundaries only (zero per-tick D2H, exact double-ron/riichi/fuuro/dama/Oorasu accounting).
__global__ void __launch_bounds__(256, 4) v72_eval_record_combat_kernel(EvalCombatArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.active_games || a.latched_done[g] != 0U) {
        return;
    }
    const mahcu::LaneRolloutMeta& mp = a.pre_meta[g];
    if (mp.done != 0U) {
        return;
    }
    const mahcu::fast::ColdMeta& cm = a.post_cold[g];
    const U32 rpack =
        a.post_hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kRoundPack)];
    const bool post_term = (((rpack >> 28U) & 1U) != 0U) || (((rpack >> 29U) & 1U) != 0U);
    const int next_ix = static_cast<int>(static_cast<std::int8_t>(rpack & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<std::int8_t>((rpack >> 8U) & 0xFFU));
    const int lw_raw = next_ix - last_ix + 1;
    const int post_live_wall = (lw_raw < 0) ? 0 : ((lw_raw > 70) ? 70 : lw_raw);
    const bool kyoku_end = post_term || (cm.round != mp.round) || (cm.honba != mp.honba) ||
        (post_live_wall > static_cast<int>(mp.live_wall));
    if (!kyoku_end) {
        return;
    }

    const int hero_seat = g & 3;
    const bool sw = (a.lane_swap != nullptr) ? (a.lane_swap[g] != 0U) : (a.swap_seats != 0);
    const U32 hero_bit = 1U << static_cast<unsigned int>(hero_seat);
    const U32 cand_mask = sw ? (0xFU ^ hero_bit) : hero_bit;
    // Accumulate 1v3 (dir 0) and 3v1 (dir 1) combat counters separately so --bidirectional never
    // pools 3 hero seats of 3v1 self-play with 1 hero seat of 1v3 (75% self-play bias!).
    unsigned long long* const cb = a.combat_out + (sw ? kEvalCombatSlots : 0);

    const int actor = static_cast<int>(mp.current_player) & 3;
    const int act = a.merged_act[g];
    const uint2 pf = a.pre_flags[g];
    const U32 pre_pend = (pf.y >> 4U) & 0xFU;
    const int pre_last = static_cast<int>((pf.y >> 12U) & 7U) - 1;

    U32 winner_mask = 0U;
    bool is_tsumo_win = false;
    bool is_ron_settled = false;
    int kyotaku_winner = -1;
    if (act == mahcu::kActionTsumo && cm.score[actor] > mp.scores[actor]) {
        winner_mask = 1U << static_cast<unsigned int>(actor);
        is_tsumo_win = true;
        kyotaku_winner = actor;
    } else if (act == mahcu::kActionRon || pre_pend != 0U) {
        const U32 w_cand =
            pre_pend | ((act == mahcu::kActionRon) ? (1U << static_cast<unsigned int>(actor)) : 0U);
        bool any_gain = false;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (((w_cand >> static_cast<unsigned int>(p)) & 1U) != 0U &&
                cm.score[p] > mp.scores[p]) {
                any_gain = true;
            }
        }
        if (any_gain) {
            winner_mask = w_cand;
            is_ron_settled = true;
            int best_dist = 99;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (((winner_mask >> static_cast<unsigned int>(p)) & 1U) != 0U && pre_last >= 0 &&
                    pre_last < 4) {
                    const int dist = (p - pre_last + 4) & 3;
                    if (dist < best_dist) {
                        best_dist = dist;
                        kyotaku_winner = p;
                    }
                }
            }
        }
    }

    const int pre_kyotaku_u100 = static_cast<int>(mp.kyotaku) * mahcu::kRiichiBetScore;
    const bool is_oorasu = (mp.round >= 7);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (((cand_mask >> static_cast<unsigned int>(p)) & 1U) == 0U) {
            continue;
        }
        atomicAdd(&cb[kCombatKyokus], 1ULL);
        // Special abortive draws end one tick later on kActionKyuushu, after accept_riichi() has
        // already updated riichi[p] (4-Riichi / 4-Kan) or skipped it (Triple-Ron), and Riichi
        // requires >= 4 live draws (never haitei). Thus pre-step riichi[p] is exact on kyoku end.
        const bool did_riichi = (((pf.x >> static_cast<unsigned int>(p)) & 1U) != 0U);
        if (did_riichi) {
            atomicAdd(&cb[kCombatRiichis], 1ULL);
        }
        const bool is_concealed = (((pf.x >> static_cast<unsigned int>(24 + p)) & 1U) != 0U);
        if (!is_concealed) {
            atomicAdd(&cb[kCombatCalls], 1ULL);
        }
        if (((winner_mask >> static_cast<unsigned int>(p)) & 1U) != 0U) {
            atomicAdd(&cb[kCombatWins], 1ULL);
            if (is_tsumo_win) {
                atomicAdd(&cb[kCombatTsumos], 1ULL);
            }
            if (!did_riichi && is_concealed) {
                atomicAdd(&cb[kCombatDamaWins], 1ULL);
            }
            int gain_u100 = cm.score[p] - mp.scores[p];
            if (p == kyotaku_winner) {
                gain_u100 -= pre_kyotaku_u100;
            }
            if (gain_u100 > 0) {
                atomicAdd(
                    &cb[kCombatWinPtsSum],
                    static_cast<unsigned long long>(gain_u100) * 100ULL
                );
            }
            if (is_oorasu && eval_rank_of_meta(mp, p) == 3) {
                atomicAdd(&cb[kCombatOorasu4thWins], 1ULL);
                if (post_term && eval_rank_of_cold(cm, p) == 3) {
                    atomicAdd(&cb[kCombatCertBottomWins], 1ULL);
                }
            }
        }
        if (is_ron_settled && p == pre_last && cm.score[p] < mp.scores[p]) {
            atomicAdd(&cb[kCombatDealins], 1ULL);
            atomicAdd(
                &cb[kCombatDealinPtsSum],
                static_cast<unsigned long long>(mp.scores[p] - cm.score[p]) * 100ULL
            );
        }
    }

    if (a.lane_hanchan_flags != nullptr) {
        std::uint16_t hf = a.lane_hanchan_flags[g];
        if (!post_term) {
            if (cm.round == 4 && (hf & kHfSeenS1) == 0U) {
                hf = static_cast<std::uint16_t>(hf | kHfSeenS1);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (eval_rank_of_cold(cm, p) == 1) {
                        hf = static_cast<std::uint16_t>(hf | (1U << static_cast<unsigned int>(p)));
                    }
                }
            }
            if (cm.round == 7 && (hf & kHfSeenS4) == 0U) {
                hf = static_cast<std::uint16_t>(hf | kHfSeenS4);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    if (eval_rank_of_cold(cm, p) == 3) {
                        hf = static_cast<std::uint16_t>(
                            hf | (1U << static_cast<unsigned int>(8 + p))
                        );
                    }
                }
            }
            a.lane_hanchan_flags[g] = hf;
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (((cand_mask >> static_cast<unsigned int>(p)) & 1U) == 0U) {
                    continue;
                }
                const bool was_s1_2nd = ((hf & (1U << static_cast<unsigned int>(p))) != 0U);
                const bool was_s4_4th = ((hf & (1U << static_cast<unsigned int>(8 + p))) != 0U);
                if (was_s1_2nd || was_s4_4th) {
                    const int post_rk = eval_rank_of_cold(cm, p);
                    if (was_s1_2nd) {
                        atomicAdd(&cb[kCombatS1_2nd], 1ULL);
                        if (post_rk == 3) {
                            atomicAdd(&cb[kCombatS1_2ndTo4th], 1ULL);
                        }
                    }
                    if (was_s4_4th) {
                        atomicAdd(&cb[kCombatS4_4th], 1ULL);
                        if (post_rk < 3) {
                            atomicAdd(&cb[kCombatS4_4thEscape], 1ULL);
                        }
                    }
                }
            }
        }
    }
}

struct EvalBuffers {
    std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32 = nullptr;
    std::uint16_t* tok72_pub_bf16 = nullptr;
    std::uint16_t* tok72_compact_bf16 = nullptr;
    std::uint16_t* tok_ext_bf16 = nullptr;
    std::uint16_t* tok_ext_compact_bf16 = nullptr;
    std::int8_t* desc_dense = nullptr;
    std::uint16_t* cand_feat_dense = nullptr;
    std::int8_t* cand_desc_compact = nullptr;
    std::uint16_t* cand_feat_compact = nullptr;
    uint4* cand_slot_masks = nullptr;
    U32* cand_offsets = nullptr;
    std::uint8_t* cand_lc = nullptr;
    std::int8_t* opp_desc_compact = nullptr;
    std::uint16_t* opp_cand_feat_compact = nullptr;
    uint4* opp_slot_masks = nullptr;
    U32* opp_offsets = nullptr;
    std::uint8_t* opp_lc = nullptr;
    std::uint8_t* lc = nullptr;  // full-indexed [B] for Rung 1..4 search
    U32* events_u32 = nullptr;
    U32* events_compact_u32 = nullptr;
    std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
    float* cand_logits = nullptr;
    float* opp_logits = nullptr;
    std::int32_t* act_compact = nullptr;
    std::int32_t* cand_act = nullptr;
    std::int32_t* opp_act = nullptr;
    std::int32_t* merged_act = nullptr;
    mahcu::LaneRolloutMeta* meta = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint8_t* final_rank = nullptr;
    std::int32_t* final_score = nullptr;
    // Consolidated 7 counters: [0]=done, [1]=max_ev, [2]=cand_act_n, [3]=opp_act_n, [4]=cand_tc,
    // [5]=opp_tc, [6]=pending_done_cnt (persists across ticks until continuous refill drains it!)
    U32* d_counters = nullptr;
    std::uint8_t* cand_lane_mask = nullptr;
    std::uint8_t* opp_lane_mask = nullptr;
    int* cand_active_lanes = nullptr;
    int* opp_active_lanes = nullptr;
    U64* lane_seeds = nullptr;
    U64* lane_rng_keys = nullptr;
    std::uint8_t* lane_swap = nullptr;
    U64* slot_rng_keys_compact = nullptr;
    U32* slot_rng_steps_compact = nullptr;
    uint2* pre_flags = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    unsigned long long* d_combat = nullptr;
    EvalCompletedRecord* done_records = nullptr;
    int* refill_lanes = nullptr;
    U64* refill_seeds = nullptr;
    U64* refill_rng_keys = nullptr;
    std::uint8_t* refill_swap = nullptr;
    U32* h_u32_pinned = nullptr;
    EvalCompletedRecord* h_done_records = nullptr;
    int* h_refill_lanes = nullptr;
    U64* h_refill_seeds = nullptr;
    U64* h_refill_rng_keys = nullptr;
    std::uint8_t* h_refill_swap = nullptr;
    U32 cap_cands = 0U;
    int compact_cap = 0;
    int max_events = kV72MaxEvents;

    EvalBuffers() = default;
    EvalBuffers(const EvalBuffers&) = delete;
    EvalBuffers& operator=(const EvalBuffers&) = delete;

    void allocate(
        int B,
        int compact_b_cap,
        int cap_cands_in,
        bool need_v71,
        bool need_v72,
        bool cand_is_hydra,
        bool opp_is_hydra,
        bool need_aivat,
        bool cand_is_v73 = false,
        bool opp_is_v73 = false,
        int max_ev_in = kV72MaxEvents
    ) {
        const Sz b = static_cast<Sz>(B);
        compact_cap = std::max(B, compact_b_cap);
        const Sz cb = static_cast<Sz>(compact_cap);
        const bool need_hydra_obs = need_v71 || need_v72;
        const bool need_v73 = cand_is_v73 || opp_is_v73;
        max_events = (max_ev_in > 0) ? max_ev_in : kV72MaxEvents;
        cap_cands = static_cast<U32>(cap_cands_in);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "eval malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "eval memset");
        };
        if (need_hydra_obs) {
            mal(tok71_bf16, b * 39U * 64U);
            mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
            mal(lc, b);
            mal(act_compact, cb);
            mal(slot_rng_keys_compact, cb);
            mal(slot_rng_steps_compact, cb);
        }
        if (cand_is_hydra) {
            mal(cand_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            if (cand_is_v73) {
                mal(cand_feat_compact,
                    static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(cand_slot_masks, b);
            mal(cand_offsets, cb);
            mal(cand_lc, cb);
        }
        if (opp_is_hydra) {
            mal(opp_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            if (opp_is_v73) {
                mal(opp_cand_feat_compact,
                    static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(opp_slot_masks, b);
            mal(opp_offsets, cb);
            mal(opp_lc, cb);
        }
        if (need_v71) {
            mal(tok71_f32, b * 39U * 64U);
            mal(cand_logits, static_cast<Sz>(cap_cands));
            mal(opp_logits, static_cast<Sz>(cap_cands));
        }
        if (need_v72) {
            mal(tok72_pub_bf16, b * static_cast<Sz>(kV72PublicWireFloats));
            mal(tok72_compact_bf16, cb * static_cast<Sz>(kV72PublicWireFloats));
            mal(events_u32, b * static_cast<Sz>(max_events));
            mal(events_compact_u32, cb * static_cast<Sz>(max_events));
            mal(event_lens, b);
            mal(event_lens_compact, cb);
        }
        if (need_v73) {
            mal(tok_ext_bf16, b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            mal(tok_ext_compact_bf16, cb * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            mal(cand_feat_dense,
                b * static_cast<Sz>(kMaxActV71) * static_cast<Sz>(kV73CandFeatCols));
        }
        if (need_aivat) {
            mal(aivat_states, b);
        }
        mal(cand_act, b);
        mal(opp_act, b);
        mal(merged_act, b);
        mal(meta, b);
        mal(latched_done, b);
        mal(final_rank, b);
        mal(final_score, b);
        mal(d_counters, 7U);
        mal(cand_lane_mask, b);
        mal(opp_lane_mask, b);
        mal(cand_active_lanes, b);
        mal(opp_active_lanes, b);
        mal(lane_seeds, b);
        mal(lane_rng_keys, b);
        mal(lane_swap, b);
        mal(pre_flags, b);
        mal(lane_hanchan_flags, b);
        mal(d_combat, static_cast<Sz>(2 * kEvalCombatSlots));
        mal(done_records, b);
        mal(refill_lanes, b);
        mal(refill_seeds, b);
        mal(refill_rng_keys, b);
        mal(refill_swap, b);
        ck(cudaMallocHost(&h_u32_pinned, 7U * sizeof(U32)), "eval host u32");
        ck(cudaMallocHost(&h_done_records, b * sizeof(EvalCompletedRecord)), "eval host done recs");
        ck(cudaMallocHost(&h_refill_lanes, b * sizeof(int)), "eval host refill lanes");
        ck(cudaMallocHost(&h_refill_seeds, b * sizeof(U64)), "eval host refill seeds");
        ck(cudaMallocHost(&h_refill_rng_keys, b * sizeof(U64)), "eval host refill rng keys");
        ck(cudaMallocHost(&h_refill_swap, b * sizeof(std::uint8_t)), "eval host refill swap");
    }

    ~EvalBuffers() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok71_bf16);
        fr(tok71_f32);
        fr(tok72_pub_bf16);
        fr(tok72_compact_bf16);
        fr(tok_ext_bf16);
        fr(tok_ext_compact_bf16);
        fr(desc_dense);
        fr(cand_feat_dense);
        fr(cand_desc_compact);
        fr(cand_feat_compact);
        fr(cand_slot_masks);
        fr(cand_offsets);
        fr(cand_lc);
        fr(opp_desc_compact);
        fr(opp_cand_feat_compact);
        fr(opp_slot_masks);
        fr(opp_offsets);
        fr(opp_lc);
        fr(lc);
        fr(events_u32);
        fr(events_compact_u32);
        fr(event_lens);
        fr(event_lens_compact);
        fr(cand_logits);
        fr(opp_logits);
        fr(act_compact);
        fr(cand_act);
        fr(opp_act);
        fr(merged_act);
        fr(meta);
        fr(aivat_states);
        fr(latched_done);
        fr(final_rank);
        fr(final_score);
        fr(d_counters);
        fr(cand_lane_mask);
        fr(opp_lane_mask);
        fr(cand_active_lanes);
        fr(opp_active_lanes);
        fr(lane_seeds);
        fr(lane_rng_keys);
        fr(lane_swap);
        fr(slot_rng_keys_compact);
        fr(slot_rng_steps_compact);
        fr(pre_flags);
        fr(lane_hanchan_flags);
        fr(d_combat);
        fr(done_records);
        fr(refill_lanes);
        fr(refill_seeds);
        fr(refill_rng_keys);
        fr(refill_swap);
        auto fr_host = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
                p = nullptr;
            }
        };
        fr_host(h_u32_pinned);
        fr_host(h_done_records);
        fr_host(h_refill_lanes);
        fr_host(h_refill_seeds);
        fr_host(h_refill_rng_keys);
        fr_host(h_refill_swap);
    }
};

int bucket_hydra_batch_hopper(int n) noexcept {
    static constexpr int kB[] = {32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    for (const int v : kB) {
        if (n <= v) {
            return v;
        }
    }
    return ((n + 31) / 32) * 32;
}

int bucket_hydra_evlen_hopper(int ev, int max_ev = kV72MaxEvents) noexcept {
    static constexpr int kE[] = {8, 16, 32, 48, 72, 96};
    for (const int v : kE) {
        if (v > max_ev) {
            break;
        }
        if (ev <= v) {
            return v;
        }
    }
    return max_ev;
}

int bucket_hydra_tc_hopper(int tc, int max_cands) noexcept {
    static constexpr int kTc[] = {
        256,
        512,
        768,
        1024,
        1536,
        2048,
        3072,
        4096,
        6144,
        8192,
        12288,
        16384,
        24576,
        32768,
        49152,
        65536,
        98304,
        131072
    };
    for (const int v : kTc) {
        if (tc <= v) {
            return std::min(v, max_cands);
        }
    }
    return std::min(((tc + 63) / 64) * 64, max_cands);
}

struct HydraEvalGraphKey {
    const std::int8_t* desc = nullptr;
    const std::uint16_t* cand_feat = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    int b_pad = 0;
    int evlen_pad = 0;
    int tc_pad = 0;

    bool operator==(const HydraEvalGraphKey& o) const noexcept {
        return desc == o.desc && cand_feat == o.cand_feat && offsets == o.offsets && lc == o.lc &&
            b_pad == o.b_pad && evlen_pad == o.evlen_pad && tc_pad == o.tc_pad;
    }
};

struct HydraEvalGraphKeyHash {
    Sz operator()(const HydraEvalGraphKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = reinterpret_cast<Sz>(x.desc) * kMix;
        h ^= reinterpret_cast<Sz>(x.cand_feat) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.offsets) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.lc) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.b_pad) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.evlen_pad) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.tc_pad) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

struct HydraEvalGraphEntry {
    int seen = 0;
    cudaGraphExec_t exec = nullptr;
    bool failed = false;
};

struct EvalInferSide {
    const std::uint8_t* lane_mask = nullptr;
    const int* active_lanes = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint16_t* cand_feat_compact = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    int active_n = 0;
    int tc = 0;
    int active_evlen = 1;
    float inv_t = 0.0F;
    U64 rng_step = 0ULL;
    U64 rng_seed = 0ULL;
    U32 rng_stream_id = 0U;
    float* v71_logits_buf = nullptr;
    std::int32_t* out_actions = nullptr;
    std::int32_t* out_actions_mirror = nullptr;
    const mahcu::u32* fast_hot = nullptr;
    bool apply_agari_cert_0ply = false;
};

struct EvalSlotModel {
    std::string family;
    bool is_hopper = false;
    V72ModelConfig v72_cfg{};
    std::unique_ptr<V72ModelParams> v72;
    std::unique_ptr<V72ModelWorkspace> ws_v72;
    std::unique_ptr<hydra3::v71::V71PolicyParams> v71;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> ws_v71;
    std::unique_ptr<hydra3::v71::V71PolicyRunner> run_v71;
    std::unique_ptr<hydra3::ext::MortalV4GpuEngine> mortal;
    std::unique_ptr<hydra3::ext::EpsilonPrismGpuEngine> epsilon;
    std::unordered_map<HydraEvalGraphKey, HydraEvalGraphEntry, HydraEvalGraphKeyHash> v72_graphs;

    ~EvalSlotModel() {
        for (auto& kv : v72_graphs) {
            if (kv.second.exec != nullptr) {
                (void)cudaGraphExecDestroy(kv.second.exec);
                kv.second.exec = nullptr;
            }
        }
        v72_graphs.clear();
    }

    void init(
        const std::string& type,
        const std::string& arch,
        const std::string& ckpt,
        bool fp32,
        const std::string& prec_str,
        int B,
        int compact_b_cap,
        int cap_cands,
        bool hopper,
        U64 seed
    ) {
        family = type;
        is_hopper = hopper;
        if (fp32 && prec_str != "auto" && prec_str != "fp32") {
            throw std::invalid_argument(
                "run_v72_paired_eval: conflicting fp32 flag with precision: " + prec_str
            );
        }
        const std::string eff_prec = (fp32 && prec_str == "auto") ? std::string("fp32") : prec_str;
        if (type == "v72") {
            if (eff_prec != "auto" && eff_prec != "bf16") {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported v72 precision (only bf16/auto supported): " +
                    eff_prec
                );
            }
            v72_cfg = v72_actor_config_from_name(arch);
            if (!ckpt.empty() && ckpt != "__synthetic__") {
                apply_v72_safetensors_meta(ckpt, v72_cfg);
            }
            v72 = std::make_unique<V72ModelParams>();
            v72->allocate_and_init(v72_cfg, seed, false);
            if (!ckpt.empty() && ckpt != "__synthetic__") {
                v72->load_safetensors(ckpt, false);
            }
            ws_v72 = std::make_unique<V72ModelWorkspace>();
            ws_v72->allocate(v72_cfg, std::max(B, compact_b_cap), cap_cands, true);
        } else if (type == "v71") {
            hydra3::v71::PrecisionMode prec = hydra3::v71::PrecisionMode::Bf16Sr;
            if (eff_prec == "fp32") {
                prec = hydra3::v71::PrecisionMode::Fp32;
            } else if (eff_prec == "tf32") {
                prec = hydra3::v71::PrecisionMode::Tf32;
            } else if (eff_prec == "bf16" || eff_prec == "auto") {
                prec = hydra3::v71::PrecisionMode::Bf16Sr;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported v71 precision: " + prec_str
                );
            }
            if (ckpt.empty() || ckpt == "__synthetic__") {
                hydra3::v71::V71ModelConfig v71c{};
                v71 = std::make_unique<hydra3::v71::V71PolicyParams>(v71c, prec);
                v71->init_seeded(seed);
                if (prec == hydra3::v71::PrecisionMode::Bf16Sr) {
                    v71->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
                }
            } else {
                v71 = hydra3::v71::load_v71_checkpoint_new(ckpt, prec);
            }
            ws_v71 = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
                v71->config(),
                B,
                cap_cands,
                prec,
                prec == hydra3::v71::PrecisionMode::Bf16Sr
            );
            run_v71 = std::make_unique<hydra3::v71::V71PolicyRunner>();
        } else if (type == "mortal0308") {
            if (ckpt.empty()) {
                throw std::invalid_argument(
                    "run_v72_paired_eval: mortal0308 requires exported safetensors path"
                );
            }
            hydra3::ext::MortalV4Config mcfg{};
            mcfg.weights_safetensors = ckpt;
            if (eff_prec == "fp32") {
                mcfg.precision = hydra3::ext::MortalPrecision::Fp32;
            } else if (eff_prec == "tf32") {
                mcfg.precision = hydra3::ext::MortalPrecision::Tf32;
            } else if (eff_prec == "bf16" || eff_prec == "auto") {
                mcfg.precision = hydra3::ext::MortalPrecision::Bf16;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported mortal0308 precision: " + prec_str
                );
            }
            mortal = std::make_unique<hydra3::ext::MortalV4GpuEngine>(mcfg, B);
        } else if (type == "epsilon760") {
            if (ckpt.empty()) {
                throw std::invalid_argument(
                    "run_v72_paired_eval: epsilon760 requires DJL weights.bin path"
                );
            }
            hydra3::ext::EpsilonPrismConfig ecfg{};
            ecfg.weights_bin = ckpt;
            if (eff_prec == "bf16") {
                ecfg.precision = hydra3::ext::EpsilonPrecision::Bf16;
            } else if (eff_prec == "fp32") {
                ecfg.precision = hydra3::ext::EpsilonPrecision::Fp32;
            } else if (eff_prec == "tf32" || eff_prec == "auto") {
                // Default "auto" to TF32: 997/1000 (99.70%) exact FP32 parity at ~3.7x faster GEMM!
                ecfg.precision = hydra3::ext::EpsilonPrecision::Tf32;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported epsilon760 precision: " + prec_str
                );
            }
            epsilon = std::make_unique<hydra3::ext::EpsilonPrismGpuEngine>(ecfg, B);
        } else {
            throw std::invalid_argument("run_v72_paired_eval: unsupported model type: " + type);
        }
    }

    void infer_actions(
        const mahcu::CudaBatch& batch,
        const EvalBuffers& buf,
        const EvalInferSide& s,
        cudaStream_t stream
    ) {
        if (s.active_n <= 0) {
            return;
        }
        if (family == "mortal0308") {
            mortal->infer_active_lanes_async(
                batch,
                s.active_lanes,
                s.active_n,
                s.out_actions,
                stream
            );
            return;
        }
        if (family == "epsilon760") {
            epsilon->infer_active_lanes_async(
                batch,
                s.active_lanes,
                s.active_n,
                s.out_actions,
                stream
            );
            return;
        }
        if (s.tc <= 0) {
            return;
        }
        const bool is_v72 = (family == "v72");
        const bool is_v73 = is_v72 && v72_cfg.is_v73_wire();
        const bool use_ev = is_v72 && v72_cfg.enable_event_gru;
        const int model_max_ev = is_v72 ? v72_cfg.effective_max_events() : kV72MaxEvents;
        // Rank 5 (Hopper-isolated): canonical batch/evlen/tc buckets kill 452-nvjet explosion,
        // hit lt_cache_gh200.bin WGMMA plans, avoid Event-GRU cudaMallocAsync (b*ev >= 256), and
        // unlock cached CUDA Graphs for hot recurring bucket triples!
        const int b_pad = (is_v72 && is_hopper)
            ? std::min(ws_v72->max_batch, bucket_hydra_batch_hopper(s.active_n))
            : s.active_n;
        const int ev_clamped = std::min(s.active_evlen, model_max_ev);
        const int evlen_pad = use_ev
            ? (is_hopper ? bucket_hydra_evlen_hopper(ev_clamped, model_max_ev) : ev_clamped)
            : 0;
        const int tc_pad =
            (is_v72 && is_hopper) ? bucket_hydra_tc_hopper(s.tc, ws_v72->max_cands) : s.tc;

        const bool use_slot_rng = (s.inv_t > 0.0F) && (buf.lane_rng_keys != nullptr) &&
            (buf.slot_rng_keys_compact != nullptr) && (buf.slot_rng_steps_compact != nullptr) &&
            (s.fast_hot != nullptr);
        v72_eval_gather_hydra_tok_kernel<<<static_cast<unsigned int>(b_pad), 256U, 0U, stream>>>(
            {s.active_lanes,
             s.active_n,
             b_pad,
             is_v72 ? nullptr : buf.tok71_bf16,
             is_v72 ? nullptr : buf.tok71_f32,
             is_v72 ? buf.tok72_pub_bf16 : nullptr,
             is_v72 ? buf.tok72_compact_bf16 : nullptr,
             is_v73 ? buf.tok_ext_bf16 : nullptr,
             is_v73 ? buf.tok_ext_compact_bf16 : nullptr,
             use_ev ? buf.events_u32 : nullptr,
             use_ev ? buf.events_compact_u32 : nullptr,
             use_ev ? buf.event_lens : nullptr,
             use_ev ? buf.event_lens_compact : nullptr,
             use_slot_rng ? buf.lane_rng_keys : nullptr,
             use_slot_rng ? s.fast_hot : nullptr,
             use_slot_rng ? buf.slot_rng_keys_compact : nullptr,
             use_slot_rng ? buf.slot_rng_steps_compact : nullptr,
             buf.max_events}
        );
        if (is_v72 && v72_cfg.enable_s3_equiv && buf.tok72_compact_bf16 != nullptr) {
            mahcu::cuda_detail::launch_packet_v73_sanitize_s3(
                s.active_n,
                buf.tok72_compact_bf16,
                stream
            );
        }

        const float* logits = s.v71_logits_buf;
        float* logits_mut = s.v71_logits_buf;
        if (is_v72) {
            V72ForwardInput fin{};
            fin.batch = b_pad;
            fin.total_cands = tc_pad;
            fin.tokens_bf16 = reinterpret_cast<const Bf16*>(buf.tok72_compact_bf16);
            fin.tok_ext_bf16 =
                is_v73 ? reinterpret_cast<const Bf16*>(buf.tok_ext_compact_bf16) : nullptr;
            fin.cand_feat_bf16 =
                is_v73 ? reinterpret_cast<const Bf16*>(s.cand_feat_compact) : nullptr;
            fin.desc_i8 = s.desc_compact;
            fin.offsets = s.offsets;
            fin.legal_count = s.lc;
            fin.events_u32 = use_ev ? buf.events_compact_u32 : nullptr;
            fin.event_lens = use_ev ? buf.event_lens_compact : nullptr;
            fin.event_seq_len = evlen_pad;
            fin.event_stride = use_ev ? buf.max_events : 0;
            fin.skip_value_head = true;
            fin.skip_belief_heads = true;
            V72ForwardOutput fout{};
            bool launched_graph = false;
            if (is_hopper && stream != nullptr) {
                const HydraEvalGraphKey gkey{
                    s.desc_compact,
                    is_v73 ? s.cand_feat_compact : nullptr,
                    s.offsets,
                    s.lc,
                    b_pad,
                    evlen_pad,
                    tc_pad
                };
                auto it = v72_graphs.find(gkey);
                if (it == v72_graphs.end() && v72_graphs.size() < 64U) {
                    it = v72_graphs.emplace(gkey, HydraEvalGraphEntry{}).first;
                }
                if (it != v72_graphs.end()) {
                    auto& ent = it->second;
                    ++ent.seen;
                    if (ent.exec != nullptr) {
                        ck(cudaGraphLaunch(ent.exec, stream), "eval v72 graph launch");
                        logits = ws_v72->logits_out;
                        launched_graph = true;
                    } else if (!ent.failed && ent.seen == 16) {
                        // All cuBLASLt plans (calls>=12) & EVT/Event-GRU attrs are already warm!
                        cudaGraph_t graph = nullptr;
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
                            cudaSuccess) {
                            bool cap_ok = true;
                            try {
                                v72_model_forward(*v72, *ws_v72, fin, fout, false, stream);
                            } catch (...) {
                                cap_ok = false;
                            }
                            const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                            if (cap_ok && end_err == cudaSuccess && graph != nullptr) {
                                cudaGraphExec_t exec = nullptr;
                                if (cudaGraphInstantiate(&exec, graph, 0ULL) == cudaSuccess) {
                                    ent.exec = exec;
                                    ck(cudaGraphLaunch(ent.exec, stream), "eval v72 graph launch");
                                    logits = ws_v72->logits_out;
                                    launched_graph = true;
                                } else {
                                    (void)cudaGetLastError();
                                    ent.failed = true;
                                }
                            } else {
                                (void)cudaGetLastError();
                                ent.failed = true;
                            }
                            if (graph != nullptr) {
                                (void)cudaGraphDestroy(graph);
                            }
                        } else {
                            (void)cudaGetLastError();
                            ent.failed = true;
                        }
                    }
                }
            }
            if (!launched_graph) {
                v72_model_forward(*v72, *ws_v72, fin, fout, false, stream);
                logits = fout.action_logits;
            }
            logits_mut = ws_v72->logits_out;
        } else {
            hydra3::v71::V71ForwardInputs tin{};
            tin.tokens_f32 = buf.tok71_f32;
            tin.desc_i8 = s.desc_compact;
            tin.offsets = s.offsets;
            tin.legal_count = s.lc;
            tin.batch = s.active_n;
            tin.total_cands = s.tc;
            tin.cand_cap = s.tc;
            tin.run_value_hl = false;
            tin.run_belief_b12 = false;
            tin.run_belief_b3 = false;
            tin.expect_backward = false;
            tin.run_critic = false;
            hydra3::v71::V71ForwardOutputs tout{};
            tout.logits_out = s.v71_logits_buf;
            run_v71->forward(*v71, *ws_v71, tin, tout, stream);
        }
        // Strictly AFTER v72_model_forward / cudaGraphLaunch (OUTSIDE CUDA Graph capture!)
        // and BEFORE logsoftmax_sample: optional Hero-only 0-ply RC-7 AgariOrder.CERTIFIED clamp.
        if (s.apply_agari_cert_0ply && is_v72 && buf.tok72_compact_bf16 != nullptr &&
            logits_mut != nullptr) {
            eval_detail::launch_v72_eval_apply_agari_cert_0ply(
                buf.tok72_compact_bf16,
                s.desc_compact,
                s.offsets,
                s.lc,
                logits_mut,
                s.active_n,
                stream
            );
        }
        RlSampleV72Views sv{};
        sv.logits = logits;
        sv.desc_i8 = s.desc_compact;
        sv.offsets = s.offsets;
        sv.legal_count = s.lc;
        sv.action_id_out = buf.act_compact;
        if (use_slot_rng) {
            sv.slot_rng_keys_opt = buf.slot_rng_keys_compact;
            sv.slot_rng_steps_opt = buf.slot_rng_steps_compact;
        }
        launch_v72_logsoftmax_sample(
            {s.active_n, s.inv_t, s.rng_step, s.rng_seed, s.rng_stream_id},
            sv,
            stream
        );
        const unsigned int s_blks = static_cast<unsigned int>((s.active_n + 255) / 256);
        v72_eval_scatter_actions_kernel<<<s_blks, 256U, 0U, stream>>>(
            s.active_lanes,
            buf.act_compact,
            s.out_actions,
            s.out_actions_mirror,
            s.active_n
        );
    }
};

void copy_block_to_summary(const EvalMetricsBlock& b, V72EvalSummary& s) {
    s.games_completed = b.games_completed;
    s.quads_completed = b.quads_completed;
    s.mean_rank = b.mean_rank;
    s.mean_rank_se = b.mean_rank_se;
    s.mean_pt = b.mean_pt;
    s.mean_pt_se = b.mean_pt_se;
    s.pt_7d = b.pt_7d;
    s.pt_7d_se = b.pt_7d_se;
    s.pt_9d = b.pt_9d;
    s.pt_9d_rel = b.pt_9d_rel;
    s.pt_9d_se = b.pt_9d_se;
    s.stable_dan_houou = b.stable_dan_houou;
    s.stable_dan_houou_se = b.stable_dan_houou_se;
    s.stable_dan_tokujou = b.stable_dan_tokujou;
    s.stable_dan_tokujou_se = b.stable_dan_tokujou_se;
    s.arena_pl_norm = b.arena_pl_norm;
    s.arena_pl_norm_se = b.arena_pl_norm_se;
    s.arena_pl_raw = b.arena_pl_raw;
    s.arena_pl_raw_se = b.arena_pl_raw_se;
    s.mean_score = b.mean_score;
    s.arena_pl_raw_ci95_lo = b.arena_pl_raw_ci95_lo;
    s.arena_pl_raw_ci95_hi = b.arena_pl_raw_ci95_hi;
    s.arena_pl120_cs95_lo = b.arena_pl120_cs95_lo;
    s.arena_pl120_cs95_hi = b.arena_pl120_cs95_hi;
    s.arena_pl_raw_p05 = b.arena_pl_raw_p05;
    s.arena_pl_raw_p95 = b.arena_pl_raw_p95;
    s.pt_7d_ci95_lo = b.pt_7d_ci95_lo;
    s.pt_7d_ci95_hi = b.pt_7d_ci95_hi;
    s.pt_7d_p05 = b.pt_7d_p05;
    s.pt_7d_p95 = b.pt_7d_p95;
    s.pt_9d_rel_ci95_lo = b.pt_9d_rel_ci95_lo;
    s.pt_9d_rel_ci95_hi = b.pt_9d_rel_ci95_hi;
    s.mean_rank_ci95_lo = b.mean_rank_ci95_lo;
    s.mean_rank_ci95_hi = b.mean_rank_ci95_hi;
    s.mean_rank_p05 = b.mean_rank_p05;
    s.mean_rank_p95 = b.mean_rank_p95;
    for (int i = 0; i < 4; ++i) {
        s.rank_rates[i] = b.rank_rates[i];
    }
    s.aivat_applied = b.aivat_applied;
    s.aivat_k_folds = b.aivat_k_folds;
    s.aivat_active_channels = b.aivat_active_channels;
    s.aivat_worst_channel = b.aivat_worst_channel;
    s.aivat_max_abs_z = b.aivat_max_abs_z;
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        s.aivat_channel_z[c] = b.aivat_channel_z[c];
    }
    s.aivat_hotelling_t2 = b.aivat_hotelling_t2;
    s.aivat_hotelling_p = b.aivat_hotelling_p;
    s.aivat_hausman_z = b.aivat_hausman_z;
    s.aivat_vr_factor = b.aivat_vr_factor;
    s.raw_mean_rank = b.raw_mean_rank;
    s.raw_mean_rank_se = b.raw_mean_rank_se;
    s.raw_pt_7d = b.raw_pt_7d;
    s.raw_pt_7d_se = b.raw_pt_7d_se;
    s.raw_arena_pl_raw = b.raw_arena_pl_raw;
    s.raw_arena_pl_raw_se = b.raw_arena_pl_raw_se;
}

V72SearchR34Config resolve_eval_search_cfg(
    const V72EvalConfig& cfg,
    bool privq_fact_a_detected
) noexcept {
    V72SearchR34Config scfg{};
    scfg.rung = static_cast<V72Rung>(std::clamp(cfg.search_rung, 0, 4));
    scfg.num_worlds = cfg.search_worlds;
    scfg.uma_lambda = cfg.uma_lambda;
    scfg.utility_mode = cfg.utility_mode;
    if (cfg.search_ataraxos_core) {
        // Apply Ataraxos-Core defaults FIRST, then overlay ONLY explicitly-set CLI overrides (or
        // non-default struct fields from direct C++ callers) so Ataraxos-Core never clobbers
        // explicit --search-sparta-guard / --search-confirm-worlds / --search-depth 4 / etc.
        v72_apply_ataraxos_core_defaults(scfg);
        const std::uint32_t em = eval_detail::g_cli_explicit_search_flags;
        if ((em & eval_detail::kExplicitDepth) != 0U || cfg.search_depth != 4) {
            scfg.rollout_depth = cfg.search_depth;
        }
        if ((em & eval_detail::kExplicitTau) != 0U ||
            std::abs(cfg.search_tau - kV72DefaultSearchTau) > 1.0e-6F) {
            scfg.tau = cfg.search_tau;
        }
        if ((em & eval_detail::kExplicitOorasuTau) != 0U || cfg.search_oorasu_tau >= 0.0F) {
            scfg.oorasu_tau = cfg.search_oorasu_tau;
        }
        if ((em & eval_detail::kExplicitSpartaGuard) != 0U || cfg.search_sparta_guard) {
            scfg.use_sparta_guard = cfg.search_sparta_guard;
            scfg.sparta_z = cfg.search_sparta_z;
        }
        if ((em & eval_detail::kExplicitSpartaZ) != 0U ||
            std::abs(cfg.search_sparta_z - 2.0F) > 1.0e-6F) {
            scfg.sparta_z = cfg.search_sparta_z;
        }
        if ((em & eval_detail::kExplicitScreenWorlds) != 0U || cfg.search_screen_worlds > 0) {
            scfg.screen_worlds = cfg.search_screen_worlds;
        }
        if ((em & eval_detail::kExplicitConfirmWorlds) != 0U || cfg.search_confirm_worlds > 0) {
            scfg.confirm_worlds = cfg.search_confirm_worlds;
        }
        if ((em & eval_detail::kExplicitPolicyPortfolio) != 0U || cfg.search_policy_portfolio) {
            scfg.enable_policy_portfolio = cfg.search_policy_portfolio;
        }
    } else {
        scfg.rollout_depth = cfg.search_depth;
        scfg.tau = cfg.search_tau;
        if (cfg.search_oorasu_tau >= 0.0F) {
            scfg.oorasu_tau = cfg.search_oorasu_tau;
        }
        scfg.use_sparta_guard = cfg.search_sparta_guard;
        scfg.sparta_z = cfg.search_sparta_z;
        scfg.screen_worlds = cfg.search_screen_worlds;
        scfg.confirm_worlds = cfg.search_confirm_worlds;
        scfg.enable_policy_portfolio = cfg.search_policy_portfolio;
    }
    if (cfg.search_rollout_to_kyoku_end) {
        scfg.rollout_to_kyoku_end = true;
    }
    scfg.enable_bayes_reweight = cfg.search_bayes_reweight;
    scfg.bayes_ess_floor = cfg.search_bayes_ess_floor;
    scfg.privq_factorization_a = cfg.privq_factorization_a || privq_fact_a_detected;
    scfg.enable_agari_certified = cfg.enable_agari_certified;
    return scfg;
}

EvalCombatCounts extract_combat_counts(const unsigned long long* raw) noexcept {
    EvalCombatCounts cc{};
    cc.kyokus = static_cast<std::uint64_t>(raw[kCombatKyokus]);
    cc.wins = static_cast<std::uint64_t>(raw[kCombatWins]);
    cc.tsumos = static_cast<std::uint64_t>(raw[kCombatTsumos]);
    cc.dealins = static_cast<std::uint64_t>(raw[kCombatDealins]);
    cc.riichis = static_cast<std::uint64_t>(raw[kCombatRiichis]);
    cc.calls = static_cast<std::uint64_t>(raw[kCombatCalls]);
    cc.dama_wins = static_cast<std::uint64_t>(raw[kCombatDamaWins]);
    cc.win_pts_sum = static_cast<std::uint64_t>(raw[kCombatWinPtsSum]);
    cc.dealin_pts_sum = static_cast<std::uint64_t>(raw[kCombatDealinPtsSum]);
    cc.oorasu_4th_wins = static_cast<std::uint64_t>(raw[kCombatOorasu4thWins]);
    cc.cert_bottom_wins = static_cast<std::uint64_t>(raw[kCombatCertBottomWins]);
    cc.s1_2nd_count = static_cast<std::uint64_t>(raw[kCombatS1_2nd]);
    cc.s1_2nd_to_4th_count = static_cast<std::uint64_t>(raw[kCombatS1_2ndTo4th]);
    cc.s4_4th_count = static_cast<std::uint64_t>(raw[kCombatS4_4th]);
    cc.s4_4th_escape_count = static_cast<std::uint64_t>(raw[kCombatS4_4thEscape]);
    return cc;
}

EvalCombatCounts sum_combat_counts(const EvalCombatCounts& a, const EvalCombatCounts& b) noexcept {
    EvalCombatCounts out{};
    out.kyokus = a.kyokus + b.kyokus;
    out.wins = a.wins + b.wins;
    out.tsumos = a.tsumos + b.tsumos;
    out.dealins = a.dealins + b.dealins;
    out.riichis = a.riichis + b.riichis;
    out.calls = a.calls + b.calls;
    out.dama_wins = a.dama_wins + b.dama_wins;
    out.win_pts_sum = a.win_pts_sum + b.win_pts_sum;
    out.dealin_pts_sum = a.dealin_pts_sum + b.dealin_pts_sum;
    out.oorasu_4th_wins = a.oorasu_4th_wins + b.oorasu_4th_wins;
    out.cert_bottom_wins = a.cert_bottom_wins + b.cert_bottom_wins;
    out.s1_2nd_count = a.s1_2nd_count + b.s1_2nd_count;
    out.s1_2nd_to_4th_count = a.s1_2nd_to_4th_count + b.s1_2nd_to_4th_count;
    out.s4_4th_count = a.s4_4th_count + b.s4_4th_count;
    out.s4_4th_escape_count = a.s4_4th_escape_count + b.s4_4th_escape_count;
    return out;
}

void write_eval_json(
    const std::string& path,
    const V72EvalConfig& cfg,
    const V72EvalSummary& s,
    const V72SearchR34Config& resolved_scfg,
    const EvalCombatCounts& cc_1v3,
    const EvalCombatCounts& cc_3v1,
    const EvalCombatCounts& cc_all,
    int eff_batch_games,
    bool fused_v72_mirror
) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("run_v72_paired_eval: failed to open json_out: " + path);
    }
    auto json_escape = [](const std::string& in) -> std::string {
        std::string out;
        out.reserve(in.size());
        for (const char ch : in) {
            if (ch == '\\' || ch == '"') {
                out.push_back('\\');
            }
            out.push_back(ch);
        }
        return out;
    };
    f << std::fixed << std::setprecision(6);
    auto emit_block = [&](const EvalMetricsBlock& b, const EvalAivatFitDiag& diag) {
        f << "{"
          << "\"games\":" << b.games_completed << ",\"quads\":" << b.quads_completed
          << ",\"mean_rank\":" << b.mean_rank << ",\"mean_rank_se\":" << b.mean_rank_se
          << ",\"pt_7d\":" << b.pt_7d << ",\"pt_7d_se\":" << b.pt_7d_se << ",\"pt_9d\":" << b.pt_9d
          << ",\"pt_9d_rel\":" << b.pt_9d_rel << ",\"pt_9d_se\":" << b.pt_9d_se
          << ",\"stable_dan_houou\":" << b.stable_dan_houou
          << ",\"stable_dan_houou_se\":" << b.stable_dan_houou_se
          << ",\"stable_dan_tokujou\":" << b.stable_dan_tokujou
          << ",\"stable_dan_tokujou_se\":" << b.stable_dan_tokujou_se
          << ",\"arena_pl_norm\":" << b.arena_pl_norm
          << ",\"arena_pl_norm_se\":" << b.arena_pl_norm_se
          << ",\"arena_pl_raw\":" << b.arena_pl_raw << ",\"arena_pl_raw_se\":" << b.arena_pl_raw_se
          << ",\"arena_pl_raw_ci95_lo\":" << b.arena_pl_raw_ci95_lo
          << ",\"arena_pl_raw_ci95_hi\":" << b.arena_pl_raw_ci95_hi
          << ",\"arena_pl120_cs95_lo\":" << b.arena_pl120_cs95_lo
          << ",\"arena_pl120_cs95_hi\":" << b.arena_pl120_cs95_hi
          << ",\"arena_pl_raw_p05\":" << b.arena_pl_raw_p05
          << ",\"arena_pl_raw_p95\":" << b.arena_pl_raw_p95
          << ",\"pt_7d_ci95_lo\":" << b.pt_7d_ci95_lo << ",\"pt_7d_ci95_hi\":" << b.pt_7d_ci95_hi
          << ",\"pt_7d_p05\":" << b.pt_7d_p05 << ",\"pt_7d_p95\":" << b.pt_7d_p95
          << ",\"pt_9d_rel_ci95_lo\":" << b.pt_9d_rel_ci95_lo
          << ",\"pt_9d_rel_ci95_hi\":" << b.pt_9d_rel_ci95_hi
          << ",\"mean_rank_ci95_lo\":" << b.mean_rank_ci95_lo
          << ",\"mean_rank_ci95_hi\":" << b.mean_rank_ci95_hi
          << ",\"mean_rank_p05\":" << b.mean_rank_p05 << ",\"mean_rank_p95\":" << b.mean_rank_p95
          << ",\"mean_score\":" << b.mean_score << ",\"rank_rates\":[" << b.rank_rates[0] << ","
          << b.rank_rates[1] << "," << b.rank_rates[2] << "," << b.rank_rates[3] << "]"
          << ",\"aivat_applied\":" << (b.aivat_applied ? "true" : "false")
          << ",\"aivat_k_folds\":" << b.aivat_k_folds
          << ",\"aivat_active_channels\":" << b.aivat_active_channels
          << ",\"aivat_worst_channel\":" << b.aivat_worst_channel
          << ",\"aivat_max_abs_z\":" << b.aivat_max_abs_z
          << ",\"aivat_hotelling_t2\":" << b.aivat_hotelling_t2
          << ",\"aivat_hotelling_p\":" << b.aivat_hotelling_p
          << ",\"aivat_hausman_z\":" << b.aivat_hausman_z
          << ",\"aivat_vr_factor\":" << b.aivat_vr_factor << ",\"aivat_oof_r2\":" << diag.oof_r2
          << ",\"aivat_best_lambda\":" << diag.best_lambda
          << ",\"raw_mean_rank\":" << b.raw_mean_rank
          << ",\"raw_mean_rank_se\":" << b.raw_mean_rank_se << ",\"raw_pt_7d\":" << b.raw_pt_7d
          << ",\"raw_pt_7d_se\":" << b.raw_pt_7d_se
          << ",\"raw_arena_pl_raw\":" << b.raw_arena_pl_raw
          << ",\"raw_arena_pl_raw_se\":" << b.raw_arena_pl_raw_se << "}";
    };
    auto emit_combat_obj = [&](const EvalCombatCounts& c) {
        V72EvalSummary tmp{};
        populate_eval_combat_telemetry(c, tmp);
        f << "{"
          << "\"rate_basis\":\"per_kyoku\""
          << ",\"kyokus\":" << tmp.combat_kyokus << ",\"wins\":" << tmp.combat_wins
          << ",\"tsumos\":" << tmp.combat_tsumos << ",\"dealins\":" << tmp.combat_dealins
          << ",\"riichis\":" << tmp.combat_riichis << ",\"calls\":" << tmp.combat_calls
          << ",\"dama_wins\":" << tmp.combat_dama_wins
          << ",\"oorasu_4th_wins\":" << tmp.combat_oorasu_4th_wins
          << ",\"cert_bottom_wins\":" << tmp.combat_cert_bottom_wins
          << ",\"s1_2nd_count\":" << tmp.combat_s1_2nd_count
          << ",\"s1_2nd_to_4th_count\":" << tmp.combat_s1_2nd_to_4th_count
          << ",\"s4_4th_count\":" << tmp.combat_s4_4th_count
          << ",\"s4_4th_escape_count\":" << tmp.combat_s4_4th_escape_count
          << ",\"win_rate\":" << tmp.win_rate << ",\"tsumo_rate\":" << tmp.tsumo_rate
          << ",\"dealin_rate\":" << tmp.dealin_rate << ",\"riichi_rate\":" << tmp.riichi_rate
          << ",\"riichi_per_kyoku\":" << tmp.riichi_rate << ",\"call_rate\":" << tmp.call_rate
          << ",\"fuuro_per_kyoku\":" << tmp.call_rate << ",\"dama_rate\":" << tmp.dama_rate
          << ",\"avg_win_pts\":" << tmp.avg_win_pts << ",\"avg_dealin_pts\":" << tmp.avg_dealin_pts
          << ",\"cert_bottom_win_share\":" << tmp.cert_bottom_win_share
          << ",\"s1_2nd_to_4th_rate\":" << tmp.s1_2nd_to_4th_rate
          << ",\"s4_4th_escape_rate\":" << tmp.s4_4th_escape_rate << "}";
    };
    const std::string cand_prec_out =
        (cfg.cand_fp32 && cfg.cand_prec == "auto") ? std::string("fp32") : cfg.cand_prec;
    const std::string opp_prec_out =
        (cfg.opp_fp32 && cfg.opp_prec == "auto") ? std::string("fp32") : cfg.opp_prec;
    const bool opp_fp32_out = cfg.opp_fp32 || (cfg.opp_prec == "fp32");
    f << "{\n"
      << "  \"cand_type\": \"" << json_escape(cfg.cand_type) << "\",\n"
      << "  \"cand_arch\": \"" << json_escape(cfg.cand_arch) << "\",\n"
      << "  \"cand_prec\": \"" << json_escape(cand_prec_out) << "\",\n"
      << "  \"cand_temp\": " << cfg.cand_temp << ",\n"
      << "  \"cand_ckpt\": \"" << json_escape(cfg.cand_ckpt) << "\",\n"
      << "  \"opp_type\": \"" << json_escape(cfg.opp_type) << "\",\n"
      << "  \"opp_prec\": \"" << json_escape(opp_prec_out) << "\",\n"
      << "  \"opp_fp32\": " << (opp_fp32_out ? "true" : "false") << ",\n"
      << "  \"opp_temp\": " << cfg.opp_temp << ",\n"
      << "  \"opp_ckpt\": \"" << json_escape(cfg.opp_ckpt) << "\",\n"
      << "  \"continuous_refill\": " << (cfg.continuous_refill ? "true" : "false") << ",\n"
      << "  \"eff_batch_games\": " << eff_batch_games << ",\n"
      << "  \"fused_v72_mirror\": " << (fused_v72_mirror ? "true" : "false") << ",\n"
      << "  \"utility_mode\": \"" << v72_utility_mode_name(cfg.utility_mode) << "\",\n"
      << "  \"seed\": " << cfg.seed << ",\n"
      << "  \"search_rung\": " << cfg.search_rung << ",\n"
      << "  \"search_worlds\": " << resolved_scfg.num_worlds << ",\n"
      << "  \"search_depth\": " << resolved_scfg.rollout_depth << ",\n"
      << "  \"search_tau\": " << resolved_scfg.tau << ",\n"
      << "  \"bidirectional\": " << (s.bidirectional ? "true" : "false") << ",\n"
      << "  \"indep_dir_seeds\": " << (cfg.indep_dir_seeds ? "true" : "false") << ",\n"
      << "  \"use_aivat\": " << (cfg.use_aivat ? "true" : "false") << ",\n"
      << "  \"games_completed\": " << s.games_completed << ",\n"
      << "  \"quads_completed\": " << s.quads_completed << ",\n"
      << "  \"wall_sec\": " << s.wall_sec << ",\n"
      << "  \"games_per_sec\": " << s.games_per_sec << ",\n"
      << "  \"mean_rank\": " << s.mean_rank << ",\n"
      << "  \"mean_rank_se\": " << s.mean_rank_se << ",\n"
      << "  \"mean_pt\": " << s.mean_pt << ",\n"
      << "  \"mean_pt_se\": " << s.mean_pt_se << ",\n"
      << "  \"pt_7d\": " << s.pt_7d << ",\n"
      << "  \"pt_7d_se\": " << s.pt_7d_se << ",\n"
      << "  \"pt_9d\": " << s.pt_9d << ",\n"
      << "  \"pt_9d_rel\": " << s.pt_9d_rel << ",\n"
      << "  \"pt_9d_se\": " << s.pt_9d_se << ",\n"
      << "  \"stable_dan_houou\": " << s.stable_dan_houou << ",\n"
      << "  \"stable_dan_houou_se\": " << s.stable_dan_houou_se << ",\n"
      << "  \"stable_dan_tokujou\": " << s.stable_dan_tokujou << ",\n"
      << "  \"stable_dan_tokujou_se\": " << s.stable_dan_tokujou_se << ",\n"
      << "  \"arena_pl_norm\": " << s.arena_pl_norm << ",\n"
      << "  \"arena_pl_norm_se\": " << s.arena_pl_norm_se << ",\n"
      << "  \"arena_pl_raw\": " << s.arena_pl_raw << ",\n"
      << "  \"arena_pl_raw_se\": " << s.arena_pl_raw_se << ",\n"
      << "  \"arena_pl_raw_ci95_lo\": " << s.arena_pl_raw_ci95_lo << ",\n"
      << "  \"arena_pl_raw_ci95_hi\": " << s.arena_pl_raw_ci95_hi << ",\n"
      << "  \"arena_pl120_cs95_lo\": " << s.arena_pl120_cs95_lo << ",\n"
      << "  \"arena_pl120_cs95_hi\": " << s.arena_pl120_cs95_hi << ",\n"
      << "  \"arena_pl_raw_p05\": " << s.arena_pl_raw_p05 << ",\n"
      << "  \"arena_pl_raw_p95\": " << s.arena_pl_raw_p95 << ",\n"
      << "  \"pt_7d_ci95_lo\": " << s.pt_7d_ci95_lo << ",\n"
      << "  \"pt_7d_ci95_hi\": " << s.pt_7d_ci95_hi << ",\n"
      << "  \"pt_7d_p05\": " << s.pt_7d_p05 << ",\n"
      << "  \"pt_7d_p95\": " << s.pt_7d_p95 << ",\n"
      << "  \"pt_9d_rel_ci95_lo\": " << s.pt_9d_rel_ci95_lo << ",\n"
      << "  \"pt_9d_rel_ci95_hi\": " << s.pt_9d_rel_ci95_hi << ",\n"
      << "  \"mean_rank_ci95_lo\": " << s.mean_rank_ci95_lo << ",\n"
      << "  \"mean_rank_ci95_hi\": " << s.mean_rank_ci95_hi << ",\n"
      << "  \"mean_rank_p05\": " << s.mean_rank_p05 << ",\n"
      << "  \"mean_rank_p95\": " << s.mean_rank_p95 << ",\n"
      << "  \"mean_score\": " << s.mean_score << ",\n"
      << "  \"rank_rates\": [" << s.rank_rates[0] << "," << s.rank_rates[1] << ","
      << s.rank_rates[2] << "," << s.rank_rates[3] << "],\n"
      << "  \"aivat_applied\": " << (s.aivat_applied ? "true" : "false") << ",\n"
      << "  \"aivat_k_folds\": " << s.aivat_k_folds << ",\n"
      << "  \"aivat_active_channels\": " << s.aivat_active_channels << ",\n"
      << "  \"aivat_worst_channel\": " << s.aivat_worst_channel << ",\n"
      << "  \"aivat_max_abs_z\": " << s.aivat_max_abs_z << ",\n"
      << "  \"aivat_hotelling_t2\": " << s.aivat_hotelling_t2 << ",\n"
      << "  \"aivat_hotelling_p\": " << s.aivat_hotelling_p << ",\n"
      << "  \"aivat_hausman_z\": " << s.aivat_hausman_z << ",\n"
      << "  \"aivat_channel_z\": [";
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        if (c > 0) {
            f << ",";
        }
        f << s.aivat_channel_z[c];
    }
    f << "],\n"
      << "  \"aivat_vr_factor\": " << s.aivat_vr_factor << ",\n"
      << "  \"aivat_oof_r2\": " << s.aivat_oof_r2 << ",\n"
      << "  \"aivat_best_lambda\": " << s.aivat_best_lambda << ",\n"
      << "  \"combat_kyokus\": " << s.combat_kyokus << ",\n"
      << "  \"combat_wins\": " << s.combat_wins << ",\n"
      << "  \"combat_tsumos\": " << s.combat_tsumos << ",\n"
      << "  \"combat_dealins\": " << s.combat_dealins << ",\n"
      << "  \"combat_riichis\": " << s.combat_riichis << ",\n"
      << "  \"combat_calls\": " << s.combat_calls << ",\n"
      << "  \"combat_dama_wins\": " << s.combat_dama_wins << ",\n"
      << "  \"combat_oorasu_4th_wins\": " << s.combat_oorasu_4th_wins << ",\n"
      << "  \"combat_cert_bottom_wins\": " << s.combat_cert_bottom_wins << ",\n"
      << "  \"combat_s1_2nd_count\": " << s.combat_s1_2nd_count << ",\n"
      << "  \"combat_s1_2nd_to_4th_count\": " << s.combat_s1_2nd_to_4th_count << ",\n"
      << "  \"combat_s4_4th_count\": " << s.combat_s4_4th_count << ",\n"
      << "  \"combat_s4_4th_escape_count\": " << s.combat_s4_4th_escape_count << ",\n"
      << "  \"win_rate\": " << s.win_rate << ",\n"
      << "  \"tsumo_rate\": " << s.tsumo_rate << ",\n"
      << "  \"dealin_rate\": " << s.dealin_rate << ",\n"
      << "  \"riichi_rate\": " << s.riichi_rate << ",\n"
      << "  \"call_rate\": " << s.call_rate << ",\n"
      << "  \"dama_rate\": " << s.dama_rate << ",\n"
      << "  \"avg_win_pts\": " << s.avg_win_pts << ",\n"
      << "  \"avg_dealin_pts\": " << s.avg_dealin_pts << ",\n"
      << "  \"cert_bottom_win_share\": " << s.cert_bottom_win_share << ",\n"
      << "  \"s1_2nd_to_4th_rate\": " << s.s1_2nd_to_4th_rate << ",\n"
      << "  \"s4_4th_escape_rate\": " << s.s4_4th_escape_rate << ",\n"
      << "  \"enable_agari_certified_0ply\": "
      << (cfg.enable_agari_certified_0ply ? "true" : "false") << ",\n"
      << "  \"dual_agari_report\": " << (cfg.dual_agari_report ? "true" : "false") << ",\n"
      << "  \"dual_agari_reported\": " << (s.dual_agari_reported ? "true" : "false") << ",\n"
      << "  \"agari_cert_0ply_aivat_pl120\": " << s.agari_cert_0ply_aivat_pl120 << ",\n"
      << "  \"agari_cert_0ply_delta_pl120\": " << s.agari_cert_0ply_delta_pl120 << ",\n"
      << "  \"agari_cert_0ply_cb_share\": " << s.agari_cert_0ply_cb_share << ",\n"
      << "  \"search_calls\": " << s.search_calls << ",\n"
      << "  \"search_overrides\": " << s.search_overrides << ",\n"
      << "  \"search_override_rate\": " << s.search_override_rate << ",\n"
      << "  \"search_voi_skips\": " << s.search_voi_skips << ",\n"
      << "  \"search_voi_skip_rate\": " << s.search_voi_skip_rate << ",\n"
      << "  \"search_oorasu_calls\": " << s.search_oorasu_calls << ",\n"
      << "  \"search_oorasu_rate\": " << s.search_oorasu_rate << ",\n"
      << "  \"search_stratified_calls\": " << s.search_stratified_calls << ",\n"
      << "  \"search_stratified_rate\": " << s.search_stratified_rate << ",\n"
      << "  \"search_cont_policy_fracs\": [" << s.search_cont_policy_fracs[0] << ","
      << s.search_cont_policy_fracs[1] << "," << s.search_cont_policy_fracs[2] << "],\n"
      << "  \"search_ms_mean\": " << s.search_ms_mean << ",\n"
      << "  \"search_ms_p95\": " << s.search_ms_p95 << ",\n"
      << "  \"search_ms_max\": " << s.search_ms_max << ",\n"
      << "  \"search_confirm_eb_mean\": " << s.search_confirm_eb_mean << ",\n"
      << "  \"search_sparta_z_mean\": " << s.search_sparta_z_mean << ",\n"
      << "  \"raw_mean_rank\": " << s.raw_mean_rank << ",\n"
      << "  \"raw_mean_rank_se\": " << s.raw_mean_rank_se << ",\n"
      << "  \"raw_pt_7d\": " << s.raw_pt_7d << ",\n"
      << "  \"raw_pt_7d_se\": " << s.raw_pt_7d_se << ",\n"
      << "  \"raw_arena_pl_raw\": " << s.raw_arena_pl_raw << ",\n"
      << "  \"raw_arena_pl_raw_se\": " << s.raw_arena_pl_raw_se << ",\n"
      << "  \"dir_1v3\": ";
    emit_block(s.dir_1v3, s.dir_1v3_aivat_diag);
    f << ",\n  \"dir_3v1_opp\": ";
    emit_block(s.dir_3v1_opp, s.dir_3v1_aivat_diag);
    f << ",\n  \"combat\": ";
    emit_combat_obj(cc_1v3);
    if (s.bidirectional) {
        f << ",\n  \"combat_3v1\": ";
        emit_combat_obj(cc_3v1);
        f << ",\n  \"combat_all\": ";
        emit_combat_obj(cc_all);
    }
    auto emit_dbl_vec = [&](const char* key, const std::vector<double>& vec) {
        f << ",\n  \"" << key << "\": [";
        for (Sz i = 0U; i < vec.size(); ++i) {
            if (i > 0U) {
                f << ",";
            }
            f << vec[i];
        }
        f << "]";
    };
    if (!s.quad_pl120_net.empty()) {
        emit_dbl_vec("quad_pl120_net", s.quad_pl120_net);
    }
    if (!s.quad_raw_pl120_net.empty()) {
        emit_dbl_vec("quad_raw_pl120_net", s.quad_raw_pl120_net);
    }
    f << "\n}\n";
    f.flush();
    if (!f) {
        throw std::runtime_error("run_v72_paired_eval: failed to write eval json: " + path);
    }
}

void validate_eval_slot_config(
    const std::string& type,
    const std::string& arch,
    const std::string& ckpt,
    bool fp32,
    const std::string& prec_str
) {
    if (fp32 && prec_str != "auto" && prec_str != "fp32") {
        throw std::invalid_argument(
            "run_v72_paired_eval: conflicting fp32 flag with precision: " + prec_str
        );
    }
    if (type == "v72") {
        if (fp32 || (prec_str != "auto" && prec_str != "bf16")) {
            const std::string eff_prec =
                (fp32 && prec_str == "auto") ? std::string("fp32") : prec_str;
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v72 precision (only bf16/auto supported): " +
                eff_prec
            );
        }
        (void)v72_actor_config_from_name(arch);
    } else if (type == "v71") {
        if (prec_str != "fp32" && prec_str != "tf32" && prec_str != "bf16" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v71 precision: " + prec_str
            );
        }
    } else if (type == "mortal0308") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: mortal0308 requires exported safetensors path"
            );
        }
        if (prec_str != "fp32" && prec_str != "tf32" && prec_str != "bf16" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported mortal0308 precision: " + prec_str
            );
        }
    } else if (type == "epsilon760") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: epsilon760 requires DJL weights.bin path"
            );
        }
        if (prec_str != "bf16" && prec_str != "fp32" && prec_str != "tf32" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported epsilon760 precision: " + prec_str
            );
        }
    } else {
        throw std::invalid_argument("run_v72_paired_eval: unsupported model type: " + type);
    }
}

void validate_eval_config(const V72EvalConfig& cfg) {
    if (cfg.games <= 0 || cfg.batch_games <= 0) {
        throw std::invalid_argument("run_v72_paired_eval: games and batch_games must be > 0");
    }
    validate_eval_slot_config(
        cfg.cand_type,
        cfg.cand_arch,
        cfg.cand_ckpt,
        cfg.cand_fp32,
        cfg.cand_prec
    );
    validate_eval_slot_config(cfg.opp_type, cfg.opp_arch, cfg.opp_ckpt, cfg.opp_fp32, cfg.opp_prec);
    const bool cand_is_hydra = (cfg.cand_type == "v71" || cfg.cand_type == "v72");
    const bool opp_is_hydra = (cfg.opp_type == "v71" || cfg.opp_type == "v72");
    if ((!cand_is_hydra && cfg.cand_temp > 1.0e-4F) || (!opp_is_hydra && cfg.opp_temp > 1.0e-4F)) {
        throw std::invalid_argument(
            "run_v72_paired_eval: non-zero temperature is only supported for Hydra v71/v72 models"
        );
    }
    if (cfg.search_rung > 0) {
        if (cfg.cand_type != "v72") {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-type v72"
            );
        }
        if (cfg.cand_privq_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-privq <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 2 && cfg.cand_bnet_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 2 requires --cand-bnet <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 4 && !cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 4 requires --cand-fast <ckpt> (or "
                "__synthetic__)"
            );
        }
        (void)v72_privq_config_from_names(cfg.cand_privq_arch, cfg.cand_arch);
        const V72ModelConfig cand_v72_cfg = v72_actor_config_from_name(cfg.cand_arch);
        if (!(cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty())) {
            (void)v72_fast_config_from_names(
                cfg.cand_fast_arch,
                cand_v72_cfg,
                !cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt == cfg.cand_ckpt
            );
        }
    }
}

}  // namespace

namespace eval_detail {

void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
) {
    if (active_n <= 0 || tok72_compact == nullptr || desc_compact == nullptr ||
        offsets == nullptr || lc == nullptr || logits_io == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((active_n + 3) / 4);
    v72_eval_apply_agari_cert_0ply_kernel<<<blks, 128U, 0U, stream>>>(
        {tok72_compact, desc_compact, offsets, lc, logits_io, active_n}
    );
    ck(cudaGetLastError(), "v72_eval_apply_agari_cert_0ply");
}

}  // namespace eval_detail

V72EvalSummary run_v72_paired_eval(const V72EvalConfig& cfg) {
    validate_eval_config(cfg);
    const V72GpuTarget gpu_tgt = v72_require_gpu_target();
    const bool is_hopper = (gpu_tgt == V72GpuTarget::Gh200 || gpu_tgt == V72GpuTarget::H100);
    int eff_batch_games = cfg.batch_games;
    if (cfg.auto_batch_games && cfg.search_rung == 0) {
        if (gpu_tgt == V72GpuTarget::Gh200) {
            eff_batch_games = 2048;
        }
    }
    const bool need_v71 = (cfg.cand_type == "v71" || cfg.opp_type == "v71");
    const bool need_v72 = (cfg.cand_type == "v72" || cfg.opp_type == "v72");
    const bool cand_is_hydra = (cfg.cand_type == "v71" || cfg.cand_type == "v72");
    const bool opp_is_hydra = (cfg.opp_type == "v71" || cfg.opp_type == "v72");
    const float inv_t_c = (cfg.cand_temp > 1.0e-4F) ? (1.0F / cfg.cand_temp) : 0.0F;
    const float inv_t_o = (cfg.opp_temp > 1.0e-4F) ? (1.0F / cfg.opp_temp) : 0.0F;
    if ((!cand_is_hydra && inv_t_c > 0.0F) || (!opp_is_hydra && inv_t_o > 0.0F)) {
        throw std::invalid_argument(
            "run_v72_paired_eval: non-zero temperature is only supported for Hydra v71/v72 models"
        );
    }
    const int dir_games = cfg.bidirectional ? std::max(4, (cfg.games + 1) / 2) : cfg.games;
    const int dir_quads = std::max(1, (dir_games + 3) / 4);
    // Rank 3 + ES-02: unify 1v3 + 3v1 into ONE continuous-refill batch when --bidirectional,
    // continuous refill, and greedy temp (0.0) are active -> preserves distinct (0,1)/(2,3) RNG
    // streams for stochastic temp>0 while giving full B=2048 & 50/50 overlap on greedy evals!
    const bool use_unified_bidir = cfg.bidirectional && cfg.continuous_refill &&
        (cfg.search_rung == 0) && (dir_quads >= 1) && (inv_t_c == 0.0F) && (inv_t_o == 0.0F);
    const int total_quads_pool = use_unified_bidir ? (dir_quads * 2) : dir_quads;
    const int wave_quads = std::max(1, std::min(total_quads_pool, (eff_batch_games + 3) / 4));
    const int B = wave_quads * 4;
    // Rank 5.2: fuse identical greedy v7.2 self-play mirrors (e.g. S1 vs S1) into 1 forward/tick!
    // Must disable when Hero-only 0-ply AgariOrder.CERTIFIED (or dual report) is enabled!
    const bool agari_0ply_possible =
        (cfg.enable_agari_certified_0ply || cfg.dual_agari_report) && (cfg.search_rung == 0);
    const bool fused_v72_mirror =
        (cfg.cand_type == "v72" && cfg.opp_type == "v72" && cfg.cand_arch == cfg.opp_arch &&
         !cfg.cand_ckpt.empty() && cfg.cand_ckpt != "__synthetic__" &&
         cfg.cand_ckpt == cfg.opp_ckpt && inv_t_c == 0.0F && inv_t_o == 0.0F &&
         cfg.search_rung == 0 && !agari_0ply_possible);
    const bool opp_is_hydra_exec = opp_is_hydra && !fused_v72_mirror;

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_paired_eval: load_tables failed: " + tbl_err);
    }
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, B, cfg.seed, false);

    const int compact_b_cap = (is_hopper && need_v72) ? bucket_hydra_batch_hopper(B) : B;
    const int cap_cands = (is_hopper && need_v72) ? std::max(B * 64, 256) : (B * 64);
    EvalSlotModel cand_m, opp_m;
    cand_m.init(
        cfg.cand_type,
        cfg.cand_arch,
        cfg.cand_ckpt,
        cfg.cand_fp32,
        cfg.cand_prec,
        B,
        compact_b_cap,
        cap_cands,
        is_hopper,
        cfg.seed + 7ULL
    );
    if (!fused_v72_mirror) {
        opp_m.init(
            cfg.opp_type,
            cfg.opp_arch,
            cfg.opp_ckpt,
            cfg.opp_fp32,
            cfg.opp_prec,
            B,
            compact_b_cap,
            cap_cands,
            is_hopper,
            cfg.seed + 31ULL
        );
    }
    const bool need_events = (cand_m.family == "v72" && cand_m.v72_cfg.enable_event_gru) ||
        (!fused_v72_mirror && opp_m.family == "v72" && opp_m.v72_cfg.enable_event_gru);
    const bool cand_is_v73 = (cand_m.family == "v72" && cand_m.v72_cfg.is_v73_wire());
    const bool opp_is_v73 =
        (!fused_v72_mirror && opp_m.family == "v72" && opp_m.v72_cfg.is_v73_wire());
    const bool need_v73_wire = cand_is_v73 || opp_is_v73;
    const int eval_max_events = std::max(
        (cand_m.family == "v72") ? cand_m.v72_cfg.effective_max_events() : kV72MaxEvents,
        (!fused_v72_mirror && opp_m.family == "v72") ? opp_m.v72_cfg.effective_max_events()
                                                     : kV72MaxEvents
    );

    EvalBuffers buf;
    buf.allocate(
        B,
        compact_b_cap,
        cap_cands,
        need_v71,
        need_v72,
        cand_is_hydra,
        opp_is_hydra_exec,
        cfg.use_aivat,
        cand_is_v73,
        opp_is_v73,
        eval_max_events
    );

    struct EvalStreams {
        cudaStream_t stream = nullptr;
        cudaStream_t stream_opp = nullptr;
        cudaEvent_t ev_infer_start = nullptr;
        cudaEvent_t ev_opp_done = nullptr;

        EvalStreams() = default;
        EvalStreams(const EvalStreams&) = delete;
        EvalStreams& operator=(const EvalStreams&) = delete;

        ~EvalStreams() {
            if (stream_opp != nullptr) {
                (void)cudaStreamSynchronize(stream_opp);
            }
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
            if (ev_infer_start != nullptr) {
                (void)cudaEventDestroy(ev_infer_start);
            }
            if (ev_opp_done != nullptr) {
                (void)cudaEventDestroy(ev_opp_done);
            }
            if (stream_opp != nullptr) {
                (void)cudaStreamDestroy(stream_opp);
            }
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
            }
        }
    } es{};

    ck(cudaStreamCreate(&es.stream), "eval stream");
    if (cand_is_hydra != opp_is_hydra) {
        ck(cudaStreamCreateWithFlags(&es.stream_opp, cudaStreamNonBlocking), "eval opp stream");
        ck(cudaEventCreateWithFlags(&es.ev_infer_start, cudaEventDisableTiming), "eval ev start");
        ck(cudaEventCreateWithFlags(&es.ev_opp_done, cudaEventDisableTiming), "eval ev done");
    }
    cudaStream_t const stream = es.stream;
    cudaStream_t const stream_opp = es.stream_opp;
    cudaEvent_t const ev_infer_start = es.ev_infer_start;
    cudaEvent_t const ev_opp_done = es.ev_opp_done;

    // Optional Rung 1..4 candidate search engine (only allocated when cfg.search_rung > 0)
    std::unique_ptr<V72ModelParams> s_privq;
    std::unique_ptr<BNetV72Params> s_bnet;
    std::unique_ptr<V72ModelParams> s_fast;
    std::unique_ptr<V72SearchR34Engine> s_eng;
    std::vector<mahcu::LaneRolloutMeta> h_meta;
    std::vector<std::uint8_t> h_lc;
    std::vector<std::uint8_t> h_latched;
    std::vector<std::int32_t> h_merged_act;
    std::vector<mahcu::State> h_states;
    V72SearchR34Config resolved_scfg = resolve_eval_search_cfg(cfg, false);
    if (cfg.search_rung > 0) {
        if (cand_m.family != "v72") {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-type v72"
            );
        }
        if (cfg.cand_privq_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-privq <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 2 && cfg.cand_bnet_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 2 requires --cand-bnet <ckpt> (or "
                "__synthetic__)"
            );
        }
        const bool omit_fast_ataraxos = cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty();
        if (cfg.search_rung >= 4 && !omit_fast_ataraxos && cfg.cand_fast_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 4 requires --cand-fast <ckpt> (or "
                "__synthetic__)"
            );
        }
        V72ModelConfig q_cfg = v72_privq_config_from_names(cfg.cand_privq_arch, cfg.cand_arch);
        q_cfg.enable_dist_q_rank4 = cfg.dist_q_rank4;
        if (!cfg.cand_privq_ckpt.empty() && cfg.cand_privq_ckpt != "__synthetic__") {
            apply_v72_safetensors_meta(cfg.cand_privq_ckpt, q_cfg);
        }
        s_privq = std::make_unique<V72ModelParams>();
        s_privq->allocate_and_init(q_cfg, cfg.seed + 41ULL, false);
        if (cfg.cand_privq_ckpt != "__synthetic__") {
            s_privq->load_safetensors(cfg.cand_privq_ckpt, false);
        }
        // Respect checkpoint __metadata__["privq_factorization_a"] auto-detected during load.
        q_cfg.privq_factorization_a =
            cfg.privq_factorization_a || s_privq->cfg.privq_factorization_a;
        resolved_scfg = resolve_eval_search_cfg(cfg, s_privq->cfg.privq_factorization_a);
        BNetV72Config b_cfg{};
        b_cfg.enc_width = cand_m.v72_cfg.width;
        if (cfg.search_rung >= 2) {
            s_bnet = std::make_unique<BNetV72Params>();
            s_bnet->allocate_and_init(b_cfg, cfg.seed + 43ULL);
            if (cfg.cand_bnet_ckpt != "__synthetic__") {
                s_bnet->load_safetensors(cfg.cand_bnet_ckpt);
            }
        }
        const bool alias_fast_to_actor =
            omit_fast_ataraxos || (cfg.search_rung < 4 && cfg.cand_fast_ckpt.empty());
        V72ModelConfig f_cfg = alias_fast_to_actor
            ? cand_m.v72_cfg
            : v72_fast_config_from_names(
                  cfg.cand_fast_arch,
                  cand_m.v72_cfg,
                  !cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt == cfg.cand_ckpt
              );
        if ((cfg.search_rung >= 4 ||
             (resolved_scfg.enable_bayes_reweight && !cfg.cand_fast_ckpt.empty())) &&
            !alias_fast_to_actor) {
            if (!cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt != "__synthetic__") {
                apply_v72_safetensors_meta(cfg.cand_fast_ckpt, f_cfg);
            }
            s_fast = std::make_unique<V72ModelParams>();
            s_fast->allocate_and_init(f_cfg, cfg.seed + 47ULL, false);
            if (cfg.cand_fast_ckpt != "__synthetic__") {
                s_fast->load_safetensors(cfg.cand_fast_ckpt, false);
            }
        }
        const int kw_base = resolved_scfg.enable_bayes_reweight ? (2 * resolved_scfg.num_worlds)
                                                                : resolved_scfg.num_worlds;
        const int kw = std::max({1, kw_base, resolved_scfg.screen_worlds});
        const int rl = std::max({
            kw,
            256,
            resolved_scfg.ataraxos_core ? std::min(512, 4 * kw) : kw,
            2 * resolved_scfg.confirm_worlds,
        });
        s_eng = std::make_unique<V72SearchR34Engine>();
        s_eng->init(cand_m.v72_cfg, q_cfg, b_cfg, f_cfg, tables_owner, kw, rl);
        h_meta.resize(static_cast<Sz>(B));
        h_lc.resize(static_cast<Sz>(B));
        h_latched.resize(static_cast<Sz>(B));
        h_merged_act.resize(static_cast<Sz>(B));
        h_states.resize(static_cast<Sz>(B));
    }

    std::vector<U64> h_seeds(static_cast<Sz>(B));
    std::vector<U64> h_rng_keys(static_cast<Sz>(B));
    std::vector<std::uint8_t> h_lane_swap(static_cast<Sz>(B), 0U);
    std::vector<std::uint8_t> h_ranks(static_cast<Sz>(B));
    std::vector<std::int32_t> h_scores(static_cast<Sz>(B));
    std::vector<mahcu::AivatLaneState> h_aivat(cfg.use_aivat ? static_cast<Sz>(B) : 0U);
    U64 rng_tick = 0ULL;

    struct SearchStatsAccum {
        std::uint64_t calls = 0ULL;
        std::uint64_t overrides = 0ULL;
        std::uint64_t voi_skips = 0ULL;
        std::uint64_t oorasu_calls = 0ULL;
        std::uint64_t stratified_calls = 0ULL;
        std::uint64_t cont_counts[3] = {0ULL, 0ULL, 0ULL};
        double ms_sum = 0.0;
        double ms_max = 0.0;
        double confirm_eb_sum = 0.0;
        double sparta_z_sum = 0.0;
        std::vector<double> ms_samples;
    } search_acc{};

    const unsigned int blk_b = static_cast<unsigned int>((B + 255) / 256);
    const unsigned int cmp_blks = static_cast<unsigned int>((B + 3) / 4);
    bool active_agari_0ply =
        (!cfg.dual_agari_report) && cfg.enable_agari_certified_0ply && (cfg.search_rung == 0);

    auto compact_side_desc = [&](bool is_cand, std::uint8_t* lc_full_opt) {
        const bool side_v73 = is_cand ? cand_is_v73 : opp_is_v73;
        const EvalCompactArgs ca{
            buf.desc_dense,
            is_cand ? buf.cand_desc_compact : buf.opp_desc_compact,
            side_v73 ? buf.cand_feat_dense : nullptr,
            side_v73 ? (is_cand ? buf.cand_feat_compact : buf.opp_cand_feat_compact) : nullptr,
            is_cand ? buf.cand_slot_masks : buf.opp_slot_masks,
            is_cand ? buf.cand_offsets : buf.opp_offsets,
            is_cand ? buf.cand_lc : buf.opp_lc,
            lc_full_opt,
            is_cand ? buf.cand_active_lanes : buf.opp_active_lanes,
            is_cand ? (buf.d_counters + 2) : (buf.d_counters + 3),
            is_cand ? (buf.d_counters + 4) : (buf.d_counters + 5),
            B,
            buf.compact_cap,
            buf.cap_cands
        };
        v72_eval_count_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(ca);
        v72_eval_scan_offsets_kernel<<<1U, 256U, 0U, stream>>>(ca);
        v72_eval_compact_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(ca);
    };

    auto run_infer_both = [&](const EvalInferSide& cs, const EvalInferSide& os) {
        if (fused_v72_mirror) {
            cand_m.infer_actions(batch, buf, cs, stream);
            return;
        }
        if (cand_is_hydra != opp_is_hydra && stream_opp != nullptr) {
            const bool ext_active = cand_is_hydra ? (os.active_n > 0) : (cs.active_n > 0);
            if (ext_active) {
                ck(cudaEventRecord(ev_infer_start, stream), "eval rec infer start");
                ck(cudaStreamWaitEvent(stream_opp, ev_infer_start, 0U), "eval wait infer start");
            }
            // Launch Hydra (zero host sync) first on `stream`, then external (Mortal/Epsilon,
            // which syncs for Pass-2/meta) on `stream_opp` so both execute concurrently on GPU!
            if (cand_is_hydra) {
                cand_m.infer_actions(batch, buf, cs, stream);
                if (os.active_n > 0) {
                    opp_m.infer_actions(batch, buf, os, stream_opp);
                }
            } else {
                opp_m.infer_actions(batch, buf, os, stream);
                if (cs.active_n > 0) {
                    cand_m.infer_actions(batch, buf, cs, stream_opp);
                }
            }
            if (ext_active) {
                ck(cudaEventRecord(ev_opp_done, stream_opp), "eval rec opp done");
                ck(cudaStreamWaitEvent(stream, ev_opp_done, 0U), "eval wait opp done");
            }
        } else {
            cand_m.infer_actions(batch, buf, cs, stream);
            opp_m.infer_actions(batch, buf, os, stream);
        }
    };

    constexpr int kMaxEvalTicks = 4096;

    // Unified continuous-refill runner: handles BOTH unified 1v3+3v1 bidirectional (bidir_unified)
    // AND single-direction continuous refill, with deterministic ascending lane/desc compaction
    // and deterministic sorted-lane refill assignment!
    auto run_continuous = [&](bool bidir_unified,
                              bool single_swap,
                              std::vector<QuadEvalRecord>& out_1v3,
                              std::vector<QuadEvalRecord>& out_3v1) {
        struct QuadSeatAccum {
            std::uint8_t rank[4] = {0U, 0U, 0U, 0U};
            std::int32_t score[4] = {25000, 25000, 25000, 25000};
            float cv[4][mahcu::kAivatChannels] = {};
            std::uint8_t seen_mask = 0U;
        };
        const int n_dirs = bidir_unified ? 2 : 1;
        const int total_quads = dir_quads * n_dirs;
        const int total_games = total_quads * 4;
        std::vector<QuadSeatAccum> qseats[2];
        qseats[0].resize(static_cast<Sz>(dir_quads));
        if (bidir_unified) {
            qseats[1].resize(static_cast<Sz>(dir_quads));
        }
        std::vector<int> lane_quad(static_cast<Sz>(B), -1);
        std::vector<int> lane_dir(static_cast<Sz>(B), 0);
        int next_idx_for_seat[4] = {wave_quads, wave_quads, wave_quads, wave_quads};
        int games_finished = 0;
        const int base_refill_thresh = std::clamp(B / 32, 4, 64);

        auto decode_queue_idx = [&](int k, int& d_out, int& q_out) {
            if (bidir_unified) {
                d_out = k & 1;
                q_out = k >> 1;
            } else {
                d_out = 0;
                q_out = k;
            }
        };

        for (int k = 0; k < wave_quads; ++k) {
            int d = 0;
            int q = 0;
            decode_queue_idx(k, d, q);
            const bool sw = bidir_unified ? (d != 0) : single_swap;
            const U64 qseed = eval_quad_seed(cfg.seed, q + 1, sw, cfg.indep_dir_seeds);
            for (int s = 0; s < 4; ++s) {
                const int g = k * 4 + s;
                h_seeds[static_cast<Sz>(g)] = qseed;
                h_rng_keys[static_cast<Sz>(g)] = eval_slot_rng_key(cfg.seed, q + 1, s, sw);
                h_lane_swap[static_cast<Sz>(g)] = sw ? 1U : 0U;
                lane_dir[static_cast<Sz>(g)] = d;
                lane_quad[static_cast<Sz>(g)] = q;
            }
        }
        ck(cudaMemcpyAsync(
               buf.lane_seeds,
               h_seeds.data(),
               static_cast<Sz>(B) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d seeds");
        ck(cudaMemcpyAsync(
               buf.lane_rng_keys,
               h_rng_keys.data(),
               static_cast<Sz>(B) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d rng keys");
        if (bidir_unified) {
            ck(cudaMemcpyAsync(
                   buf.lane_swap,
                   h_lane_swap.data(),
                   static_cast<Sz>(B) * sizeof(std::uint8_t),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "eval h2d lane_swap");
        }
        batch.reset_with_seeds_async(buf.lane_seeds, stream);
        mahcu::fast::DeviceBatch fast_fb{};
        mahcu::Tables fast_tbl{};
        batch.get_fast_device_handles(&fast_fb, &fast_tbl);
        ck(cudaMemsetAsync(buf.latched_done, 0, static_cast<Sz>(B), stream), "eval zero latch");
        ck(cudaMemsetAsync(
               buf.lane_hanchan_flags,
               0,
               static_cast<Sz>(B) * sizeof(std::uint16_t),
               stream
           ),
           "eval zero hf");
        ck(cudaMemsetAsync(buf.d_counters + 6, 0, sizeof(U32), stream), "eval zero pend");
        if (cfg.use_aivat) {
            batch.aivat_reset_async(buf.aivat_states, nullptr, stream);
            batch.aivat_observe_post_step_async(buf.aivat_states, stream);
        }

        const U32 cand_stream =
            make_v72_rng_stream(V72RngDomain::Eval, 0, (!bidir_unified && single_swap) ? 2 : 0);
        const U32 opp_stream =
            make_v72_rng_stream(V72RngDomain::Eval, 0, (!bidir_unified && single_swap) ? 3 : 1);

        auto harvest_and_stage_refill = [&](U32 pend_cnt) -> int {
            if (pend_cnt == 0U) {
                return 0;
            }
            const U32 n_copy = std::min<U32>(pend_cnt, static_cast<U32>(B));
            ck(cudaMemcpyAsync(
                   buf.h_done_records,
                   buf.done_records,
                   static_cast<Sz>(n_copy) * sizeof(EvalCompletedRecord),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h done recs");
            ck(cudaMemsetAsync(buf.d_counters + 6, 0, sizeof(U32), stream), "eval zero pend");
            ck(cudaStreamSynchronize(stream), "eval sync done recs");

            // Deterministic ascending lane order guarantees 100% repeatable lane->quad assignment!
            std::sort(
                buf.h_done_records,
                buf.h_done_records + n_copy,
                [](const EvalCompletedRecord& a, const EvalCompletedRecord& b) {
                    return a.lane < b.lane;
                }
            );

            int n_refill = 0;
            for (U32 i = 0U; i < n_copy; ++i) {
                const EvalCompletedRecord& rec = buf.h_done_records[i];
                const int g = rec.lane;
                if (g < 0 || g >= B) {
                    continue;
                }
                const int q = lane_quad[static_cast<Sz>(g)];
                if (q < 0) {
                    continue;
                }
                const int d = lane_dir[static_cast<Sz>(g)];
                const int s = g & 3;
                auto& qs = qseats[d][static_cast<Sz>(q)];
                qs.rank[s] =
                    static_cast<std::uint8_t>(std::min(3, static_cast<int>(rec.final_rank)));
                qs.score[s] = rec.final_score;
                if (cfg.use_aivat) {
                    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                        qs.cv[s][c] = rec.aivat_accum[c];
                    }
                }
                qs.seen_mask = static_cast<std::uint8_t>(
                    qs.seen_mask | static_cast<std::uint8_t>(1U << static_cast<unsigned int>(s))
                );
                ++games_finished;
                if (next_idx_for_seat[s] < total_quads) {
                    const int nk = next_idx_for_seat[s]++;
                    int nd = 0;
                    int nq = 0;
                    decode_queue_idx(nk, nd, nq);
                    const bool nsw = bidir_unified ? (nd != 0) : single_swap;
                    lane_dir[static_cast<Sz>(g)] = nd;
                    lane_quad[static_cast<Sz>(g)] = nq;
                    buf.h_refill_lanes[n_refill] = g;
                    buf.h_refill_seeds[n_refill] =
                        eval_quad_seed(cfg.seed, nq + 1, nsw, cfg.indep_dir_seeds);
                    buf.h_refill_rng_keys[n_refill] = eval_slot_rng_key(cfg.seed, nq + 1, s, nsw);
                    buf.h_refill_swap[n_refill] = nsw ? 1U : 0U;
                    ++n_refill;
                } else {
                    lane_quad[static_cast<Sz>(g)] = -1;
                }
            }
            if (n_refill > 0) {
                ck(cudaMemcpyAsync(
                       buf.refill_lanes,
                       buf.h_refill_lanes,
                       static_cast<Sz>(n_refill) * sizeof(int),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "eval h2d refill lanes");
                ck(cudaMemcpyAsync(
                       buf.refill_seeds,
                       buf.h_refill_seeds,
                       static_cast<Sz>(n_refill) * sizeof(U64),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "eval h2d refill seeds");
                ck(cudaMemcpyAsync(
                       buf.refill_rng_keys,
                       buf.h_refill_rng_keys,
                       static_cast<Sz>(n_refill) * sizeof(U64),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "eval h2d refill rng keys");
                if (bidir_unified) {
                    ck(cudaMemcpyAsync(
                           buf.refill_swap,
                           buf.h_refill_swap,
                           static_cast<Sz>(n_refill) * sizeof(std::uint8_t),
                           cudaMemcpyHostToDevice,
                           stream
                       ),
                       "eval h2d refill swap");
                }
            }
            return n_refill;
        };

        auto enqueue_staged_refill = [&](int n_refill) {
            if (n_refill <= 0) {
                return;
            }
            const unsigned int r_blks = static_cast<unsigned int>((n_refill + 255) / 256);
            v72_eval_prepare_refill_kernel<<<r_blks, 256U, 0U, stream>>>(
                {buf.refill_lanes,
                 buf.refill_seeds,
                 buf.refill_rng_keys,
                 bidir_unified ? buf.refill_swap : nullptr,
                 n_refill,
                 buf.lane_seeds,
                 buf.lane_rng_keys,
                 bidir_unified ? buf.lane_swap : nullptr,
                 buf.latched_done,
                 buf.lane_hanchan_flags,
                 fast_fb.cold_queue,
                 fast_fb.cold_count,
                 cfg.use_aivat ? buf.aivat_states : nullptr}
            );
            ck(cudaGetLastError(), "eval prepare refill");
            mahcu::fast::launch_fast_reset_fallback(fast_fb, cfg.seed, fast_tbl, ecfg, stream);
            ck(cudaGetLastError(), "eval refill reset");
            batch.mark_fast_dirty();
            if (cfg.use_aivat) {
                batch.aivat_observe_post_step_async(buf.aivat_states, stream);
            }
        };

        const int n_waves_equiv = (total_quads + wave_quads - 1) / wave_quads;
        const int max_dir_ticks = std::max(kMaxEvalTicks, n_waves_equiv * kMaxEvalTicks);
        for (int tick = 0; tick < max_dir_ticks; ++tick) {
            batch.extract_lane_rollout_meta_async(buf.meta, B, stream);
            if (need_v72) {
                mahcu::PacketV72DenseViews pv{};
                pv.tok_v71_bf16 = buf.tok71_bf16;
                pv.desc_i8 = buf.desc_dense;
                pv.tok_v72_pub_bf16 = buf.tok72_pub_bf16;
                pv.events_u32 = need_events ? buf.events_u32 : nullptr;
                pv.event_lens = need_events ? buf.event_lens : nullptr;
                pv.tok_ext_bf16 = need_v73_wire ? buf.tok_ext_bf16 : nullptr;
                pv.cand_feat_bf16 = need_v73_wire ? buf.cand_feat_dense : nullptr;
                pv.max_events = eval_max_events;
                pv.enable_s3_equiv = false;  // applied per-side on compacted tokens after gather
                batch.encode_packet_v72_dense_async(pv, stream);
            } else if (need_v71) {
                mahcu::PacketV71DenseViews pv{};
                pv.tokens_bf16 = buf.tok71_bf16;
                pv.desc_i8 = buf.desc_dense;
                batch.encode_packet_v71_dense_async(pv, stream);
            }

            // Zero counters [0..5] only; [6] accumulates newly-finished lanes until drained!
            ck(cudaMemsetAsync(buf.d_counters, 0, 6U * sizeof(U32), stream), "eval zero ctrs");
            v72_eval_latch_outcomes_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta,
                 fast_fb.hot,
                 bidir_unified ? buf.lane_swap : nullptr,
                 buf.cand_act,
                 buf.opp_act,
                 nullptr,
                 buf.latched_done,
                 buf.final_rank,
                 buf.final_score,
                 buf.d_counters + 0,
                 need_events ? buf.event_lens : nullptr,
                 buf.d_counters + 1,
                 buf.cand_lane_mask,
                 buf.opp_lane_mask,
                 nullptr,
                 cfg.use_aivat ? buf.aivat_states : nullptr,
                 buf.done_records,
                 buf.d_counters + 6,
                 buf.pre_flags,
                 B,
                 (!bidir_unified && single_swap) ? 1 : 0}
            );
            v72_eval_compact_active_lanes_kernel<<<1U, 256U, 0U, stream>>>(
                {buf.cand_lane_mask,
                 buf.opp_lane_mask,
                 buf.cand_active_lanes,
                 buf.d_counters + 2,
                 buf.opp_active_lanes,
                 buf.d_counters + 3,
                 B,
                 fused_v72_mirror ? 1 : 0}
            );
            if (cand_is_hydra) {
                compact_side_desc(true, nullptr);
            }
            if (opp_is_hydra_exec) {
                compact_side_desc(false, nullptr);
            }

            ck(cudaMemcpyAsync(
                   buf.h_u32_pinned,
                   buf.d_counters,
                   7U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h ctrs");
            ck(cudaStreamSynchronize(stream), "eval sync tick");

            const U32 done_cnt = buf.h_u32_pinned[0];
            const U32 pend_cnt = buf.h_u32_pinned[6];
            const int rem_queued = (total_quads - next_idx_for_seat[0]) +
                (total_quads - next_idx_for_seat[1]) + (total_quads - next_idx_for_seat[2]) +
                (total_quads - next_idx_for_seat[3]);
            if (done_cnt >= static_cast<U32>(B)) {
                const int nr = harvest_and_stage_refill(pend_cnt);
                if (nr > 0) {
                    enqueue_staged_refill(nr);
                    continue;
                }
                break;
            }

            int staged_refill = 0;
            if (rem_queued > 0 && pend_cnt > 0U) {
                const int eff_thresh = std::min(base_refill_thresh, rem_queued);
                if (static_cast<int>(pend_cnt) >= eff_thresh) {
                    staged_refill = harvest_and_stage_refill(pend_cnt);
                }
            }

            const int active_evlen =
                std::max(1, std::min<int>(eval_max_events, static_cast<int>(buf.h_u32_pinned[1])));
            const int cand_act_n = static_cast<int>(buf.h_u32_pinned[2]);
            const int opp_act_n = static_cast<int>(buf.h_u32_pinned[3]);
            const int cand_tc = static_cast<int>(std::min<U32>(buf.h_u32_pinned[4], buf.cap_cands));
            const int opp_tc = static_cast<int>(std::min<U32>(buf.h_u32_pinned[5], buf.cap_cands));

            ++rng_tick;
            run_infer_both(
                {buf.cand_lane_mask,
                 buf.cand_active_lanes,
                 buf.cand_desc_compact,
                 cand_is_v73 ? buf.cand_feat_compact : nullptr,
                 buf.cand_offsets,
                 buf.cand_lc,
                 cand_act_n,
                 cand_tc,
                 active_evlen,
                 inv_t_c,
                 rng_tick,
                 cfg.seed,
                 cand_stream,
                 buf.cand_logits,
                 buf.cand_act,
                 fused_v72_mirror ? buf.opp_act : nullptr,
                 fast_fb.hot,
                 active_agari_0ply},
                {buf.opp_lane_mask,
                 buf.opp_active_lanes,
                 buf.opp_desc_compact,
                 opp_is_v73 ? buf.opp_cand_feat_compact : nullptr,
                 buf.opp_offsets,
                 buf.opp_lc,
                 opp_act_n,
                 opp_tc,
                 active_evlen,
                 inv_t_o,
                 rng_tick,
                 cfg.seed,
                 opp_stream,
                 buf.opp_logits,
                 buf.opp_act,
                 nullptr,
                 fast_fb.hot,
                 false}
            );
            v72_eval_merge_actions_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta,     nullptr,     bidir_unified ? buf.lane_swap : nullptr,
                 buf.cand_act, buf.opp_act, buf.merged_act,
                 nullptr,      nullptr,     nullptr,
                 nullptr,      nullptr,     nullptr,
                 nullptr,      nullptr,     nullptr,
                 nullptr,      nullptr,     nullptr,
                 nullptr,      B,           (!bidir_unified && single_swap) ? 1 : 0}
            );
            if (cfg.use_aivat) {
                batch.aivat_pre_action_ura_async(buf.merged_act, buf.aivat_states, stream);
            }
            batch.step_cohort_async(buf.merged_act, stream, true);
            v72_eval_record_combat_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta,
                 buf.pre_flags,
                 buf.merged_act,
                 buf.latched_done,
                 bidir_unified ? buf.lane_swap : nullptr,
                 fast_fb.hot,
                 fast_fb.cold,
                 buf.lane_hanchan_flags,
                 buf.d_combat,
                 B,
                 (!bidir_unified && single_swap) ? 1 : 0}
            );
            if (cfg.use_aivat) {
                batch.aivat_observe_post_step_async(buf.aivat_states, stream);
            }
            if (staged_refill > 0) {
                enqueue_staged_refill(staged_refill);
            }
        }

        if (games_finished != total_games) {
            throw std::runtime_error(
                "run_v72_paired_eval: continuous refill finished " +
                std::to_string(games_finished) + " of " + std::to_string(total_games) + " games"
            );
        }
        auto emit_dir = [&](int d, std::vector<QuadEvalRecord>& dst) {
            dst.clear();
            dst.reserve(static_cast<Sz>(dir_quads));
            for (int q = 0; q < dir_quads; ++q) {
                const auto& qs = qseats[d][static_cast<Sz>(q)];
                if (qs.seen_mask != 0xFU) {
                    throw std::runtime_error(
                        "run_v72_paired_eval: incomplete seat mask for quad " + std::to_string(q)
                    );
                }
                QuadEvalRecord rec{};
                for (int r = 0; r < 4; ++r) {
                    rec.p[r] = 0.0;
                }
                double sc = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const int rk = std::min(3, static_cast<int>(qs.rank[s]));
                    rec.p[rk] += 0.25;
                    sc += static_cast<double>(qs.score[s]);
                    if (cfg.use_aivat) {
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            rec.cv[c] += 0.25 * static_cast<double>(qs.cv[s][c]);
                        }
                    }
                }
                rec.mean_score = sc * 0.25;
                dst.push_back(rec);
            }
        };
        emit_dir(0, out_1v3);
        if (bidir_unified) {
            emit_dir(1, out_3v1);
        }
    };

    auto run_wave_direction = [&](bool swap_seats) -> std::vector<QuadEvalRecord> {
        std::vector<QuadEvalRecord> out;
        out.reserve(static_cast<Sz>(dir_quads));
        const U32 cand_stream = make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 2 : 0);
        const U32 opp_stream = make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 3 : 1);

        int quads_done = 0;
        while (quads_done < dir_quads) {
            const int active_quads = std::min(wave_quads, dir_quads - quads_done);
            for (int q = 0; q < wave_quads; ++q) {
                const U64 qseed =
                    eval_quad_seed(cfg.seed, quads_done + q + 1, swap_seats, cfg.indep_dir_seeds);
                for (int s = 0; s < 4; ++s) {
                    const Sz idx = static_cast<Sz>(q * 4 + s);
                    h_seeds[idx] = qseed;
                    h_rng_keys[idx] =
                        eval_slot_rng_key(cfg.seed, quads_done + q + 1, s, swap_seats);
                }
            }
            ck(cudaMemcpyAsync(
                   buf.lane_seeds,
                   h_seeds.data(),
                   static_cast<Sz>(B) * sizeof(U64),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "eval h2d seeds");
            ck(cudaMemcpyAsync(
                   buf.lane_rng_keys,
                   h_rng_keys.data(),
                   static_cast<Sz>(B) * sizeof(U64),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "eval h2d rng keys");
            batch.reset_with_seeds_async(buf.lane_seeds, stream);
            mahcu::fast::DeviceBatch fast_fb{};
            mahcu::Tables fast_tbl{};
            batch.get_fast_device_handles(&fast_fb, &fast_tbl);
            ck(cudaMemsetAsync(buf.latched_done, 0, static_cast<Sz>(B), stream), "eval zero latch");
            ck(cudaMemsetAsync(
                   buf.lane_hanchan_flags,
                   0,
                   static_cast<Sz>(B) * sizeof(std::uint16_t),
                   stream
               ),
               "eval zero hf");
            ck(cudaMemsetAsync(buf.final_rank, 0, static_cast<Sz>(B), stream), "eval zero rank");
            ck(cudaMemsetAsync(
                   buf.final_score,
                   0,
                   static_cast<Sz>(B) * sizeof(std::int32_t),
                   stream
               ),
               "eval zero score");
            if (cfg.use_aivat) {
                batch.aivat_reset_async(buf.aivat_states, nullptr, stream);
                batch.aivat_observe_post_step_async(buf.aivat_states, stream);
            }

            bool wave_done = false;
            for (int tick = 0; tick < kMaxEvalTicks; ++tick) {
                batch.extract_lane_rollout_meta_async(buf.meta, B, stream);
                if (need_v72) {
                    mahcu::PacketV72DenseViews pv{};
                    pv.tok_v71_bf16 = buf.tok71_bf16;
                    pv.desc_i8 = buf.desc_dense;
                    pv.tok_v72_pub_bf16 = buf.tok72_pub_bf16;
                    pv.events_u32 = need_events ? buf.events_u32 : nullptr;
                    pv.event_lens = need_events ? buf.event_lens : nullptr;
                    pv.tok_ext_bf16 = need_v73_wire ? buf.tok_ext_bf16 : nullptr;
                    pv.cand_feat_bf16 = need_v73_wire ? buf.cand_feat_dense : nullptr;
                    pv.max_events = eval_max_events;
                    pv.enable_s3_equiv =
                        false;  // applied per-side on compacted tokens after gather
                    batch.encode_packet_v72_dense_async(pv, stream);
                } else if (need_v71) {
                    mahcu::PacketV71DenseViews pv{};
                    pv.tokens_bf16 = buf.tok71_bf16;
                    pv.desc_i8 = buf.desc_dense;
                    batch.encode_packet_v71_dense_async(pv, stream);
                }

                ck(cudaMemsetAsync(buf.d_counters, 0, 6U * sizeof(U32), stream), "eval zero ctrs");
                v72_eval_latch_outcomes_kernel<<<blk_b, 256U, 0U, stream>>>(
                    {buf.meta,
                     fast_fb.hot,
                     nullptr,
                     buf.cand_act,
                     buf.opp_act,
                     nullptr,
                     buf.latched_done,
                     buf.final_rank,
                     buf.final_score,
                     buf.d_counters + 0,
                     need_events ? buf.event_lens : nullptr,
                     buf.d_counters + 1,
                     buf.cand_lane_mask,
                     buf.opp_lane_mask,
                     (s_eng != nullptr) ? buf.lc : nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     buf.pre_flags,
                     B,
                     swap_seats ? 1 : 0}
                );
                v72_eval_compact_active_lanes_kernel<<<1U, 256U, 0U, stream>>>(
                    {buf.cand_lane_mask,
                     buf.opp_lane_mask,
                     buf.cand_active_lanes,
                     buf.d_counters + 2,
                     buf.opp_active_lanes,
                     buf.d_counters + 3,
                     B,
                     fused_v72_mirror ? 1 : 0}
                );

                if (cand_is_hydra) {
                    compact_side_desc(true, (s_eng != nullptr) ? buf.lc : nullptr);
                }
                if (opp_is_hydra_exec) {
                    compact_side_desc(false, nullptr);
                }

                ck(cudaMemcpyAsync(
                       buf.h_u32_pinned,
                       buf.d_counters,
                       6U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "eval d2h ctrs");
                ck(cudaStreamSynchronize(stream), "eval sync tick");
                if (buf.h_u32_pinned[0] >= static_cast<U32>(B)) {
                    wave_done = true;
                    break;
                }
                const int active_evlen = std::max(
                    1,
                    std::min<int>(eval_max_events, static_cast<int>(buf.h_u32_pinned[1]))
                );
                const int cand_act_n = static_cast<int>(buf.h_u32_pinned[2]);
                const int opp_act_n = static_cast<int>(buf.h_u32_pinned[3]);
                const int cand_tc =
                    static_cast<int>(std::min<U32>(buf.h_u32_pinned[4], buf.cap_cands));
                const int opp_tc =
                    static_cast<int>(std::min<U32>(buf.h_u32_pinned[5], buf.cap_cands));

                ++rng_tick;
                run_infer_both(
                    {buf.cand_lane_mask,
                     buf.cand_active_lanes,
                     buf.cand_desc_compact,
                     cand_is_v73 ? buf.cand_feat_compact : nullptr,
                     buf.cand_offsets,
                     buf.cand_lc,
                     cand_act_n,
                     cand_tc,
                     active_evlen,
                     inv_t_c,
                     rng_tick,
                     cfg.seed,
                     cand_stream,
                     buf.cand_logits,
                     buf.cand_act,
                     fused_v72_mirror ? buf.opp_act : nullptr,
                     fast_fb.hot,
                     active_agari_0ply},
                    {buf.opp_lane_mask,
                     buf.opp_active_lanes,
                     buf.opp_desc_compact,
                     opp_is_v73 ? buf.opp_cand_feat_compact : nullptr,
                     buf.opp_offsets,
                     buf.opp_lc,
                     opp_act_n,
                     opp_tc,
                     active_evlen,
                     inv_t_o,
                     rng_tick,
                     cfg.seed,
                     opp_stream,
                     buf.opp_logits,
                     buf.opp_act,
                     nullptr,
                     fast_fb.hot,
                     false}
                );
                v72_eval_merge_actions_kernel<<<blk_b, 256U, 0U, stream>>>(
                    {buf.meta,          nullptr, nullptr, buf.cand_act, buf.opp_act,
                     buf.merged_act,    nullptr, nullptr, nullptr,      nullptr,
                     nullptr,           nullptr, nullptr, nullptr,      nullptr,
                     nullptr,           nullptr, nullptr, nullptr,      B,
                     swap_seats ? 1 : 0}
                );

                if (s_eng != nullptr) {
                    ck(cudaMemcpyAsync(
                           h_meta.data(),
                           buf.meta,
                           static_cast<Sz>(B) * sizeof(mahcu::LaneRolloutMeta),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s meta");
                    ck(cudaMemcpyAsync(
                           h_lc.data(),
                           buf.lc,
                           static_cast<Sz>(B),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s lc");
                    ck(cudaMemcpyAsync(
                           h_latched.data(),
                           buf.latched_done,
                           static_cast<Sz>(B),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s latch");
                    ck(cudaMemcpyAsync(
                           h_merged_act.data(),
                           buf.merged_act,
                           static_cast<Sz>(B) * sizeof(std::int32_t),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s act");
                    ck(cudaStreamSynchronize(stream), "eval s sync");
                    auto is_cand_lane = [&](int g) -> bool {
                        const bool eq =
                            (static_cast<int>(h_meta[static_cast<Sz>(g)].current_player) & 3) ==
                            (g & 3);
                        return eq != swap_seats;
                    };
                    bool any_cand = false;
                    for (int g = 0; g < B; ++g) {
                        if (h_latched[static_cast<Sz>(g)] == 0U && h_lc[static_cast<Sz>(g)] > 1U &&
                            is_cand_lane(g)) {
                            any_cand = true;
                            break;
                        }
                    }
                    if (any_cand) {
                        batch.download_states_on_stream(h_states.data(), stream);
                        ck(cudaStreamSynchronize(stream), "eval s dl");
                        for (int g = 0; g < B; ++g) {
                            if (h_latched[static_cast<Sz>(g)] == 0U &&
                                h_lc[static_cast<Sz>(g)] > 1U && is_cand_lane(g)) {
                                V72SearchR34Config scfg = resolved_scfg;
                                scfg.rng_seed = cfg.seed ^
                                    (static_cast<U64>(quads_done + (swap_seats ? 0x100000 : 0)) *
                                     static_cast<U64>(0xBF58476D1CE4E5B9ULL)) ^
                                    (rng_tick * static_cast<U64>(0x94D049BB133111EBULL)) ^
                                    (static_cast<U64>(g) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
                                const auto t_s0 = std::chrono::steady_clock::now();
                                const ScopedActiveAgariRuleConfig rc_guard(ecfg.rules);
                                const auto sr = s_eng->search_state(
                                    *cand_m.v72,
                                    s_privq.get(),
                                    s_bnet.get(),
                                    s_fast.get(),
                                    h_states[static_cast<Sz>(g)],
                                    scfg,
                                    stream
                                );
                                const double s_ms = std::chrono::duration<double, std::milli>(
                                                        std::chrono::steady_clock::now() - t_s0
                                )
                                                        .count();
                                const std::int32_t prior_act = h_merged_act[static_cast<Sz>(g)];
                                h_merged_act[static_cast<Sz>(g)] = sr.base.best_mahcu_action;
                                ++search_acc.calls;
                                if (sr.base.best_mahcu_action != prior_act) {
                                    ++search_acc.overrides;
                                }
                                if (sr.voi_skipped) {
                                    ++search_acc.voi_skips;
                                }
                                if (sr.oorasu_active) {
                                    ++search_acc.oorasu_calls;
                                }
                                if (sr.stratified_used) {
                                    ++search_acc.stratified_calls;
                                }
                                const int cpol = std::clamp(sr.best_continuation_policy, 0, 2);
                                ++search_acc.cont_counts[cpol];
                                search_acc.ms_sum += s_ms;
                                search_acc.ms_max = std::max(search_acc.ms_max, s_ms);
                                search_acc.confirm_eb_sum +=
                                    static_cast<double>(sr.confirm_eb_lower);
                                search_acc.sparta_z_sum +=
                                    static_cast<double>(sr.sparta_z_vs_prior);
                                if (search_acc.ms_samples.size() < 262144U) {
                                    search_acc.ms_samples.push_back(s_ms);
                                }
                            }
                        }
                        ck(cudaMemcpyAsync(
                               buf.merged_act,
                               h_merged_act.data(),
                               static_cast<Sz>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice,
                               stream
                           ),
                           "eval s h2d");
                    }
                }
                if (cfg.use_aivat) {
                    batch.aivat_pre_action_ura_async(buf.merged_act, buf.aivat_states, stream);
                }
                batch.step_cohort_async(buf.merged_act, stream, true);
                v72_eval_record_combat_kernel<<<blk_b, 256U, 0U, stream>>>(
                    {buf.meta,
                     buf.pre_flags,
                     buf.merged_act,
                     buf.latched_done,
                     nullptr,
                     fast_fb.hot,
                     fast_fb.cold,
                     buf.lane_hanchan_flags,
                     buf.d_combat,
                     active_quads * 4,
                     swap_seats ? 1 : 0}
                );
                if (cfg.use_aivat) {
                    batch.aivat_observe_post_step_async(buf.aivat_states, stream);
                }
            }
            if (!wave_done) {
                throw std::runtime_error(
                    "run_v72_paired_eval: wave exceeded kMaxEvalTicks=" +
                    std::to_string(kMaxEvalTicks)
                );
            }

            ck(cudaMemcpyAsync(
                   h_ranks.data(),
                   buf.final_rank,
                   static_cast<Sz>(B),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h ranks");
            ck(cudaMemcpyAsync(
                   h_scores.data(),
                   buf.final_score,
                   static_cast<Sz>(B) * sizeof(std::int32_t),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h scores");
            if (cfg.use_aivat) {
                ck(cudaMemcpyAsync(
                       h_aivat.data(),
                       buf.aivat_states,
                       static_cast<Sz>(B) * sizeof(mahcu::AivatLaneState),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "eval d2h aivat");
            }
            ck(cudaStreamSynchronize(stream), "eval sync wave");

            for (int q = 0; q < active_quads; ++q) {
                QuadEvalRecord rec{};
                for (int r = 0; r < 4; ++r) {
                    rec.p[r] = 0.0;
                }
                double sc = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const Sz idx = static_cast<Sz>(q * 4 + s);
                    const int rk = std::min(3, static_cast<int>(h_ranks[idx]));
                    rec.p[rk] += 0.25;
                    sc += static_cast<double>(h_scores[idx]);
                    if (cfg.use_aivat) {
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            rec.cv[c] += 0.25 * static_cast<double>(h_aivat[idx].accum[c]);
                        }
                    }
                }
                rec.mean_score = sc * 0.25;
                out.push_back(rec);
            }
            quads_done += active_quads;
        }
        return out;
    };

    auto run_eval_pass = [&](bool enable_agari_pass,
                             std::vector<QuadEvalRecord>& q_1v3,
                             std::vector<QuadEvalRecord>& q_3v1,
                             unsigned long long combat_out[2 * kEvalCombatSlots]) {
        active_agari_0ply = enable_agari_pass;
        rng_tick = 0ULL;
        q_1v3.clear();
        q_3v1.clear();
        ck(cudaMemsetAsync(
               buf.d_combat,
               0,
               static_cast<Sz>(2 * kEvalCombatSlots) * sizeof(unsigned long long),
               stream
           ),
           "eval zero combat");
        if (use_unified_bidir) {
            run_continuous(true, false, q_1v3, q_3v1);
        } else if (cfg.continuous_refill && s_eng == nullptr && dir_quads > wave_quads) {
            std::vector<QuadEvalRecord> unused_3v1;
            run_continuous(false, false, q_1v3, unused_3v1);
            if (cfg.bidirectional) {
                run_continuous(false, true, q_3v1, unused_3v1);
            }
        } else {
            q_1v3 = run_wave_direction(false);
            if (cfg.bidirectional) {
                q_3v1 = run_wave_direction(true);
            }
        }
        ck(cudaMemcpyAsync(
               combat_out,
               buf.d_combat,
               static_cast<Sz>(2 * kEvalCombatSlots) * sizeof(unsigned long long),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "eval d2h combat");
        ck(cudaStreamSynchronize(stream), "eval sync combat");
    };

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<QuadEvalRecord> quads_1v3;
    std::vector<QuadEvalRecord> quads_3v1_opp;
    unsigned long long h_combat[2 * kEvalCombatSlots] = {};
    const bool pass1_agari =
        (!cfg.dual_agari_report) && cfg.enable_agari_certified_0ply && (cfg.search_rung == 0);
    run_eval_pass(pass1_agari, quads_1v3, quads_3v1_opp, h_combat);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    V72EvalSummary sum{};
    sum.bidirectional = cfg.bidirectional;
    const EvalCombatCounts cc_1v3 = extract_combat_counts(h_combat);
    const EvalCombatCounts cc_3v1 = extract_combat_counts(h_combat + kEvalCombatSlots);
    const EvalCombatCounts cc_all = sum_combat_counts(cc_1v3, cc_3v1);
    // Primary combat telemetry is pure 1v3 (matching non-bidirectional semantics and avoiding the
    // 75% 3v1 self-play seat-pooling bias); bidirectional JSON also emits combat_3v1 & combat_all.
    populate_eval_combat_telemetry(cc_1v3, sum);

    auto rates_to_pl120 = [](const std::array<double, 4>& p) -> double {
        return 90.0 * p[0] + 50.0 * p[1] - 10.0 * p[2] - 130.0 * p[3];
    };
    if (cfg.bidirectional) {
        std::vector<std::array<double, 4>> adj_net_rates;
        std::vector<std::array<double, 4>> raw_net_rates;
        EvalAivatFitDiag net_diag{};
        const EvalMetricsBlock net = combine_bidirectional_quads_with_diag(
            quads_1v3,
            quads_3v1_opp,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &sum.dir_1v3,
            &sum.dir_3v1_opp,
            &adj_net_rates,
            &raw_net_rates,
            cfg.indep_dir_seeds,
            &net_diag,
            &sum.dir_1v3_aivat_diag,
            &sum.dir_3v1_aivat_diag
        );
        copy_block_to_summary(net, sum);
        sum.aivat_oof_r2 = net_diag.oof_r2;
        sum.aivat_best_lambda = net_diag.best_lambda;
        sum.quad_pl120_net.reserve(adj_net_rates.size());
        for (const auto& p : adj_net_rates) {
            sum.quad_pl120_net.push_back(rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(raw_net_rates.size());
        for (const auto& p : raw_net_rates) {
            sum.quad_raw_pl120_net.push_back(rates_to_pl120(p));
        }
    } else {
        std::vector<std::array<double, 4>> adj_1v3_rates;
        const EvalMetricsBlock s1 = summarize_eval_quads_with_diag(
            quads_1v3,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &adj_1v3_rates,
            &sum.dir_1v3_aivat_diag
        );
        sum.dir_1v3 = s1;
        copy_block_to_summary(s1, sum);
        sum.aivat_oof_r2 = sum.dir_1v3_aivat_diag.oof_r2;
        sum.aivat_best_lambda = sum.dir_1v3_aivat_diag.best_lambda;
        sum.quad_pl120_net.reserve(adj_1v3_rates.size());
        for (const auto& p : adj_1v3_rates) {
            sum.quad_pl120_net.push_back(rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(quads_1v3.size());
        for (const auto& q : quads_1v3) {
            sum.quad_raw_pl120_net.push_back(
                90.0 * q.p[0] + 50.0 * q.p[1] - 10.0 * q.p[2] - 130.0 * q.p[3]
            );
        }
    }
    sum.wall_sec = sec;
    sum.games_per_sec = (sec > 1.0e-9) ? (static_cast<double>(sum.games_completed) / sec) : 0.0;

    if (cfg.dual_agari_report && cfg.search_rung == 0) {
        std::vector<QuadEvalRecord> cert_1v3;
        std::vector<QuadEvalRecord> cert_3v1;
        unsigned long long h_combat_cert[2 * kEvalCombatSlots] = {};
        run_eval_pass(true, cert_1v3, cert_3v1, h_combat_cert);
        const EvalMetricsBlock cert_block = cfg.bidirectional
            ? combine_bidirectional_quads_with_diag(
                  cert_1v3,
                  cert_3v1,
                  static_cast<double>(cfg.uma_lambda),
                  cfg.use_aivat,
                  nullptr,
                  nullptr,
                  nullptr,
                  nullptr,
                  cfg.indep_dir_seeds
              )
            : summarize_eval_quads_with_diag(
                  cert_1v3,
                  static_cast<double>(cfg.uma_lambda),
                  cfg.use_aivat
              );
        const EvalCombatCounts cc_1v3_cert = extract_combat_counts(h_combat_cert);
        const double raw_pl120 = 120.0 * sum.arena_pl_raw;
        const double cert_pl120 = 120.0 * cert_block.arena_pl_raw;
        sum.dual_agari_reported = true;
        sum.agari_cert_0ply_aivat_pl120 = cert_pl120;
        sum.agari_cert_0ply_delta_pl120 = cert_pl120 - raw_pl120;
        sum.agari_cert_0ply_cb_share = (cc_1v3_cert.oorasu_4th_wins > 0ULL)
            ? (static_cast<double>(cc_1v3_cert.cert_bottom_wins) /
               static_cast<double>(cc_1v3_cert.oorasu_4th_wins))
            : 0.0;
    }
    if (search_acc.calls > 0ULL) {
        const double inv_c = 1.0 / static_cast<double>(search_acc.calls);
        sum.search_calls = search_acc.calls;
        sum.search_overrides = search_acc.overrides;
        sum.search_voi_skips = search_acc.voi_skips;
        sum.search_oorasu_calls = search_acc.oorasu_calls;
        sum.search_stratified_calls = search_acc.stratified_calls;
        for (int i = 0; i < 3; ++i) {
            sum.search_cont_policy_counts[i] = search_acc.cont_counts[i];
            sum.search_cont_policy_fracs[i] =
                static_cast<double>(search_acc.cont_counts[i]) * inv_c;
        }
        sum.search_override_rate = static_cast<double>(search_acc.overrides) * inv_c;
        sum.search_voi_skip_rate = static_cast<double>(search_acc.voi_skips) * inv_c;
        sum.search_oorasu_rate = static_cast<double>(search_acc.oorasu_calls) * inv_c;
        sum.search_stratified_rate = static_cast<double>(search_acc.stratified_calls) * inv_c;
        sum.search_ms_mean = search_acc.ms_sum * inv_c;
        sum.search_ms_max = search_acc.ms_max;
        sum.search_confirm_eb_mean = search_acc.confirm_eb_sum * inv_c;
        sum.search_sparta_z_mean = search_acc.sparta_z_sum * inv_c;
        if (!search_acc.ms_samples.empty()) {
            std::ranges::sort(search_acc.ms_samples);
            const Sz idx95 = std::min(
                search_acc.ms_samples.size() - 1U,
                static_cast<Sz>(
                    std::ceil(0.95 * static_cast<double>(search_acc.ms_samples.size())) - 1.0
                )
            );
            sum.search_ms_p95 = search_acc.ms_samples[idx95];
        }
    }
    if (!cfg.json_out.empty()) {
        write_eval_json(
            cfg.json_out,
            cfg,
            sum,
            resolved_scfg,
            cc_1v3,
            cc_3v1,
            cc_all,
            eff_batch_games,
            fused_v72_mirror
        );
    }
    return sum;
}

void run_v72_eval_refill_aivat_sanitizer_smoke(const std::string& assets_dir, std::uint64_t seed) {
    mahcu::TableSet tbl{};
    std::string err;
    if (!mahcu::load_tables(assets_dir, tbl, err)) {
        throw std::runtime_error("eval refill smoke load_tables failed: " + err);
    }
    constexpr int kB = 8;
    constexpr int kRefill = 4;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, kB, seed, false);
    batch.reset();

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "eval smoke stream");

    struct BufGuard {
        cudaStream_t st = nullptr;
        int* refill_lanes = nullptr;
        U64* refill_seeds = nullptr;
        U64* refill_rng_keys = nullptr;
        std::uint8_t* refill_swap = nullptr;
        U64* lane_seeds = nullptr;
        U64* lane_rng_keys = nullptr;
        std::uint8_t* lane_swap = nullptr;
        std::uint8_t* latched_done = nullptr;
        std::uint16_t* lane_hanchan_flags = nullptr;
        mahcu::AivatLaneState* aivat_states = nullptr;

        ~BufGuard() noexcept {
            (void)cudaFree(aivat_states);
            (void)cudaFree(lane_hanchan_flags);
            (void)cudaFree(latched_done);
            (void)cudaFree(lane_swap);
            (void)cudaFree(lane_rng_keys);
            (void)cudaFree(lane_seeds);
            (void)cudaFree(refill_swap);
            (void)cudaFree(refill_rng_keys);
            (void)cudaFree(refill_seeds);
            (void)cudaFree(refill_lanes);
            if (st != nullptr) {
                (void)cudaStreamDestroy(st);
            }
        }
    } g{stream};

    ck(cudaMalloc(&g.refill_lanes, static_cast<Sz>(kRefill) * sizeof(int)), "smoke refill_lanes");
    ck(cudaMalloc(&g.refill_seeds, static_cast<Sz>(kRefill) * sizeof(U64)), "smoke refill_seeds");
    ck(cudaMalloc(&g.refill_rng_keys, static_cast<Sz>(kRefill) * sizeof(U64)),
       "smoke refill_rng_keys");
    ck(cudaMalloc(&g.refill_swap, static_cast<Sz>(kRefill) * sizeof(std::uint8_t)),
       "smoke refill_swap");
    ck(cudaMalloc(&g.lane_seeds, static_cast<Sz>(kB) * sizeof(U64)), "smoke lane_seeds");
    ck(cudaMalloc(&g.lane_rng_keys, static_cast<Sz>(kB) * sizeof(U64)), "smoke lane_rng_keys");
    ck(cudaMalloc(&g.lane_swap, static_cast<Sz>(kB) * sizeof(std::uint8_t)), "smoke lane_swap");
    ck(cudaMalloc(&g.latched_done, static_cast<Sz>(kB) * sizeof(std::uint8_t)),
       "smoke latched_done");
    ck(cudaMalloc(&g.lane_hanchan_flags, static_cast<Sz>(kB) * sizeof(std::uint16_t)),
       "smoke lane_hanchan_flags");
    ck(cudaMalloc(&g.aivat_states, static_cast<Sz>(kB) * sizeof(mahcu::AivatLaneState)),
       "smoke aivat_states");

    ck(cudaMemsetAsync(g.lane_seeds, 0, static_cast<Sz>(kB) * sizeof(U64), stream), "zero seeds");
    ck(cudaMemsetAsync(g.lane_rng_keys, 0, static_cast<Sz>(kB) * sizeof(U64), stream), "zero keys");
    ck(cudaMemsetAsync(g.lane_swap, 0, static_cast<Sz>(kB), stream), "zero swap");
    ck(cudaMemsetAsync(g.latched_done, 1, static_cast<Sz>(kB), stream), "init done");
    ck(cudaMemsetAsync(
           g.lane_hanchan_flags,
           1,
           static_cast<Sz>(kB) * sizeof(std::uint16_t),
           stream
       ),
       "init flags");

    const std::array<int, kRefill> h_lanes{0, 1, 2, 3};
    const std::array<U64, kRefill> h_seeds{seed + 1U, seed + 2U, seed + 3U, seed + 4U};
    const std::array<U64, kRefill> h_keys{seed + 11U, seed + 12U, seed + 13U, seed + 14U};
    const std::array<std::uint8_t, kRefill> h_swap{0U, 1U, 0U, 1U};
    ck(cudaMemcpyAsync(
           g.refill_lanes,
           h_lanes.data(),
           sizeof(h_lanes),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d lanes");
    ck(cudaMemcpyAsync(
           g.refill_seeds,
           h_seeds.data(),
           sizeof(h_seeds),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d seeds");
    ck(cudaMemcpyAsync(
           g.refill_rng_keys,
           h_keys.data(),
           sizeof(h_keys),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d keys");
    ck(cudaMemcpyAsync(
           g.refill_swap,
           h_swap.data(),
           sizeof(h_swap),
           cudaMemcpyHostToDevice,
           stream
       ),
       "h2d swap");

    batch.reset_with_seeds_async(g.lane_seeds, stream);
    batch.aivat_reset_async(g.aivat_states, nullptr, stream);
    mahcu::fast::DeviceBatch fast_fb{};
    mahcu::Tables fast_tbl{};
    batch.get_fast_device_handles(&fast_fb, &fast_tbl);

    v72_eval_prepare_refill_kernel<<<1U, 256U, 0U, stream>>>(
        {g.refill_lanes,
         g.refill_seeds,
         g.refill_rng_keys,
         g.refill_swap,
         kRefill,
         g.lane_seeds,
         g.lane_rng_keys,
         g.lane_swap,
         g.latched_done,
         g.lane_hanchan_flags,
         fast_fb.cold_queue,
         fast_fb.cold_count,
         g.aivat_states}
    );
    ck(cudaGetLastError(), "eval smoke prepare refill");
    mahcu::fast::launch_fast_reset_fallback(fast_fb, seed, fast_tbl, ecfg, stream);
    ck(cudaGetLastError(), "eval smoke refill reset");
    batch.mark_fast_dirty();
    batch.aivat_observe_post_step_async(g.aivat_states, stream);
    ck(cudaStreamSynchronize(stream), "eval smoke sync");
}

}  // namespace hydra3::v72
