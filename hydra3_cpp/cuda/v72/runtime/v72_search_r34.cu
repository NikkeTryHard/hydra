#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/action.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxAct = 125;

template <typename T>
bool model_cfg_has_fact_a_r34(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __host__ __forceinline__ float rank_util_hd(int rank, float uma_lambda) noexcept {
    if (rank == 0) {
        return 1.0F;
    }
    if (rank == 1) {
        return 0.5F;
    }
    if (rank == 2) {
        return 0.0F;
    }
    return -(uma_lambda / 6.0F);
}

__device__ __host__ __forceinline__ float rank_util_payoff(int rank, V72PayoffVec pv) noexcept {
    if (rank <= 0) {
        return pv.u[0];
    }
    if (rank == 1) {
        return pv.u[1];
    }
    if (rank == 2) {
        return pv.u[2];
    }
    return pv.u[3];
}

struct Scores4 {
    std::int32_t s0 = 0;
    std::int32_t s1 = 0;
    std::int32_t s2 = 0;
    std::int32_t s3 = 0;
};

__device__ __host__ __forceinline__ std::int32_t get_s4(Scores4 s, int idx) noexcept {
    return (idx == 0) ? s.s0 : ((idx == 1) ? s.s1 : ((idx == 2) ? s.s2 : s.s3));
}

__device__ __host__ __forceinline__ void add_s4(Scores4& s, int idx, std::int32_t dv) noexcept {
    if (idx == 0) {
        s.s0 += dv;
    } else if (idx == 1) {
        s.s1 += dv;
    } else if (idx == 2) {
        s.s2 += dv;
    } else {
        s.s3 += dv;
    }
}

__device__ __host__ __forceinline__ int get_iw4(U32 iw_pack, int idx) noexcept {
    return static_cast<int>((iw_pack >> static_cast<U32>((idx & 3) * 8)) & 3U);
}

__device__ __host__ __forceinline__ int compute_rank_s4(
    Scores4 sc,
    U32 iw_pack,
    int target
) noexcept {
    const int st = get_s4(sc, target);
    const int wt = get_iw4(iw_pack, target);
    int rk = 0;
    if (target != 0 && (sc.s0 > st || (sc.s0 == st && get_iw4(iw_pack, 0) < wt))) {
        ++rk;
    }
    if (target != 1 && (sc.s1 > st || (sc.s1 == st && get_iw4(iw_pack, 1) < wt))) {
        ++rk;
    }
    if (target != 2 && (sc.s2 > st || (sc.s2 == st && get_iw4(iw_pack, 2) < wt))) {
        ++rk;
    }
    if (target != 3 && (sc.s3 > st || (sc.s3 == st && get_iw4(iw_pack, 3) < wt))) {
        ++rk;
    }
    return rk;
}

__device__ __host__ __forceinline__ int ceil100_hd(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __host__ __forceinline__ bool oorasu_game_ends_s4(
    Scores4 sc,
    U32 iw_pack,
    int dealer,
    int round_num,
    bool dealer_continues
) noexcept {
    const bool tobi = (sc.s0 < 0 || sc.s1 < 0 || sc.s2 < 0 || sc.s3 < 0);
    if (tobi) {
        return true;
    }
    if (round_num < 7) {
        return false;
    }
    if (round_num >= 11 && !dealer_continues) {
        return true;  // West-4 hard end
    }
    if (dealer_continues) {
        // Agariyame: dealer wins / tenpais and is strictly 1st with >= 30,000
        return (compute_rank_s4(sc, iw_pack, dealer) == 0 && get_s4(sc, dealer) >= 30000);
    }
    const int mx01 = (sc.s0 > sc.s1) ? sc.s0 : sc.s1;
    const int mx23 = (sc.s2 > sc.s3) ? sc.s2 : sc.s3;
    const int mx = (mx01 > mx23) ? mx01 : mx23;
    // Non-dealer win or dealer noten in South-4 / West: ends iff someone >= 30,000
    return (mx >= 30000);
}

__device__ __forceinline__ U64 r4_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Kernel 1: Unpack B-Net [K, 4, 37] worlds into folded mahcu::BeliefWorldInjectViews (STACK: 0).
struct UnpackBNetWorldsArgs {
    const std::uint8_t* worlds_4x37 = nullptr;  // [K, 4, 37]
    const int* perm_worlds = nullptr;  // optional [K] world permutation for stratified rollout
    std::uint8_t* opp_hands_3x34 = nullptr;  // [K, 3, 34] folded
    std::uint8_t* opp_aka_3x3 = nullptr;  // [K, 3, 3]
    std::uint8_t* wall_bag_34 = nullptr;  // [K, 34] folded
    std::uint8_t* wall_aka_3 = nullptr;  // [K, 3]
    U64* world_seeds = nullptr;  // [K]
    int num_worlds = 0;
    U64 base_seed = 0ULL;
};

__global__ void __launch_bounds__(128, 6) v72_r3_unpack_bnet_worlds_kernel(UnpackBNetWorldsArgs a) {
    const int kw = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    const int src_kw = (a.perm_worlds != nullptr) ? a.perm_worlds[kw] : kw;
    const std::uint8_t* w4 = a.worlds_4x37 + static_cast<Sz>(src_kw) * 148U;
    if (tid < 102) {
        const int z = tid / 34;
        const int f = tid - z * 34;
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        std::uint8_t c = w4[z * 37 + f];
        if (red_f >= 0) {
            c = static_cast<std::uint8_t>(c + w4[z * 37 + red_f]);
        }
        a.opp_hands_3x34[static_cast<Sz>(kw) * 102U + static_cast<Sz>(tid)] = c;
    } else if (tid < 111) {
        const int idx = tid - 102;
        const int z = idx / 3;
        const int s = idx - z * 3;
        a.opp_aka_3x3[static_cast<Sz>(kw) * 9U + static_cast<Sz>(idx)] =
            (w4[z * 37 + 34 + s] > 0U) ? 1U : 0U;
    }
    if (tid < 34) {
        const int f = tid;
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        std::uint8_t c = w4[3 * 37 + f];
        if (red_f >= 0) {
            c = static_cast<std::uint8_t>(c + w4[3 * 37 + red_f]);
        }
        a.wall_bag_34[static_cast<Sz>(kw) * 34U + static_cast<Sz>(f)] = c;
    } else if (tid < 37) {
        const int s = tid - 34;
        a.wall_aka_3[static_cast<Sz>(kw) * 3U + static_cast<Sz>(s)] =
            (w4[3 * 37 + 34 + s] > 0U) ? 1U : 0U;
    } else if (tid == 37) {
        // Key world seed strictly by canonical original world index `src_kw` (never compacted slot).
        a.world_seeds[kw] = r4_sm64(
            a.base_seed ^ (static_cast<U64>(src_kw) * static_cast<U64>(0x9E3779B97F4A7C15ULL))
        );
    }
}

// Kernel 2: Rung-3 Analytical 34-Tile Deal-In + Exact South-4/West Oorasu pMCPA + Keiten (STACK: 0)
struct R3AdjustArgs {
    const V72OorasuState* oorasu = nullptr;
    const mahcu::DealInTable34* dealin = nullptr;
    const float* q_base = nullptr;  // [A]
    const float* actor_logits = nullptr;  // [A]
    const float* eq_logits_opt = nullptr;  // optional [A] equilibrium anchor for beta > 0
    const std::int8_t* desc_i8 = nullptr;  // [A, 16]
    float* q_r3_out = nullptr;  // [A]
    float* sigma_r3_out = nullptr;  // [A]
    float* meta4_out = nullptr;  // [4]: {best_idx, best_mahcu, v_god, oorasu_active}
    V72PayoffVec payoff{};
    int num_actions = 0;
    float dealin_blend = 0.35F;
    float tau = 0.25F;
    float beta = 0.0F;
    float oorasu_tau = -1.0F;
    bool enable_agari_certified = true;
};

__global__ void __launch_bounds__(128, 2) v72_r3_apply_dealin_and_oorasu_kernel(R3AdjustArgs a) {
    __shared__ float s_q[kMaxAct];
    __shared__ float s_logpi[kMaxAct];
    __shared__ float s_logeq[kMaxAct];
    __shared__ std::uint8_t s_cert[kMaxAct];

    const int tid = static_cast<int>(threadIdx.x);
    const int A = (a.num_actions > kMaxAct) ? kMaxAct : a.num_actions;
    const V72OorasuState& oo = *a.oorasu;
    const mahcu::DealInTable34& di = *a.dealin;
    const bool is_oorasu = (oo.round_num >= 7U);
    const int hero = static_cast<int>(oo.hero_seat) & 3;
    const int dlr = static_cast<int>(oo.dealer) & 3;
    const int kyo_pts = static_cast<int>(oo.kyotaku) * 1000;
    const int honba_ron = static_cast<int>(oo.honba) * 300;
    const int honba_tsumo = static_cast<int>(oo.honba) * 100;

    if (tid < A) {
        const float qb = (a.q_base != nullptr) ? a.q_base[tid] : 0.0F;
        const float lg = (a.actor_logits != nullptr) ? a.actor_logits[tid] : 0.0F;
        s_logpi[tid] = lg;
        s_logeq[tid] = (a.eq_logits_opt != nullptr) ? a.eq_logits_opt[tid] : lg;
        const std::int8_t* d = a.desc_i8 + static_cast<Sz>(tid) * 16U;
        const int kind = static_cast<int>(d[mahcu::token_wire_detail::kActionKind]);
        const int face = static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryFace]);
        const int is_red =
            (static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryRed]) != 0) ? 1 : 0;

        std::uint8_t c_flag = 0U;
        if (a.enable_agari_certified) {
            if (kind == mahcu::token_wire_detail::kKindRon &&
                oo.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                c_flag = static_cast<std::uint8_t>(AgariCert::CertTop);
            } else if (kind == mahcu::token_wire_detail::kKindTsumo) {
                if (oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                    c_flag = static_cast<std::uint8_t>(AgariCert::CertTop);
                } else if (
                    oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom) &&
                    oo.live_wall > 0U
                ) {
                    c_flag = static_cast<std::uint8_t>(AgariCert::CertBottom);
                }
            }
        }
        s_cert[tid] = c_flag;

        float q_adj = qb;
        const bool is_disc_like =
            (kind == mahcu::token_wire_detail::kKindDiscard ||
             kind == mahcu::token_wire_detail::kKindTsumogiri ||
             kind == mahcu::token_wire_detail::kKindRiichiDiscard);
        const bool is_ron_act = (kind == mahcu::token_wire_detail::kKindRon);
        const bool is_tsumo_act = (kind == mahcu::token_wire_detail::kKindTsumo);

        if (!is_oorasu) {
            // Non-Oorasu: Rao-Blackwellized analytical immediate deal-in risk adjustment
            if (is_disc_like && face >= 0 && face < 34) {
                const float p_ron = di.deal_in_prob[face];
                const int red_s = (face == 4) ? 0 : ((face == 13) ? 1 : ((face == 22) ? 2 : -1));
                const float e_pts = (is_red && red_s >= 0 && di.expected_ron_pts_red5[red_s] > 0.0F)
                    ? di.expected_ron_pts_red5[red_s]
                    : di.expected_ron_pts[face];
                // Convert expected Ron point loss into Tenhou utility scale (~1.0 / 25000 pts)
                const float risk_u = p_ron * (e_pts * (1.0F / 25000.0F));
                q_adj = qb - a.dealin_blend * risk_u;
            }
        } else {
            // Full South-4 / West Oorasu Exact pMCPA (zero-spill register-only Scores4)!
            const Scores4 base_sc{oo.scores[0], oo.scores[1], oo.scores[2], oo.scores[3]};
            const U32 iw_pack = static_cast<U32>(oo.init_wind[0] & 3U) |
                (static_cast<U32>(oo.init_wind[1] & 3U) << 8U) |
                (static_cast<U32>(oo.init_wind[2] & 3U) << 16U) |
                (static_cast<U32>(oo.init_wind[3] & 3U) << 24U);
            const float cur_u = rank_util_payoff(compute_rank_s4(base_sc, iw_pack, hero), a.payoff);
            const float cont_base = 0.5F * cur_u + 0.5F * qb;
            const bool has_ura_dist =
                (oo.hero_riichi != 0U) && (oo.num_ura_slots > 0U) && (oo.ura_hit_probs[0] > 0.0F);

            if (is_ron_act && oo.can_ron != 0U && oo.ron_target_seat < 4U) {
                auto eval_ron_pts = [&](int rpts) -> float {
                    Scores4 sc = base_sc;
                    const int pay = rpts + honba_ron;
                    add_s4(sc, static_cast<int>(oo.ron_target_seat), -pay);
                    add_s4(sc, hero, pay + kyo_pts);
                    const bool ends =
                        oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, hero == dlr);
                    const float tu = rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                    return ends ? tu : (0.75F * tu + 0.25F * qb);
                };
                if (has_ura_dist && oo.ron_pts_by_ura[0] > 0) {
                    float ev = 0.0F;
                    for (int k = 0; k < 9; ++k) {
                        const float pk = oo.ura_hit_probs[k];
                        if (pk > 1.0e-7F) {
                            ev += pk * eval_ron_pts(oo.ron_pts_by_ura[k]);
                        }
                    }
                    q_adj = ev;
                } else {
                    q_adj = eval_ron_pts(oo.ron_pts);
                }
            } else if (is_tsumo_act && oo.can_tsumo != 0U) {
                auto eval_tsumo_bp = [&](int bp) -> float {
                    Scores4 sc = base_sc;
                    int gain = kyo_pts;
                    for (int p = 0; p < 4; ++p) {
                        if (p == hero) {
                            continue;
                        }
                        const int mult = (hero == dlr || p == dlr) ? 2 : 1;
                        const int pay = ceil100_hd(bp * mult) + honba_tsumo;
                        add_s4(sc, p, -pay);
                        gain += pay;
                    }
                    add_s4(sc, hero, gain);
                    const bool ends =
                        oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, hero == dlr);
                    const float tu = rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                    return ends ? tu : (0.75F * tu + 0.25F * qb);
                };
                if (has_ura_dist && oo.tsumo_bp_by_ura[0] > 0) {
                    float ev = 0.0F;
                    for (int k = 0; k < 9; ++k) {
                        const float pk = oo.ura_hit_probs[k];
                        if (pk > 1.0e-7F) {
                            ev += pk * eval_tsumo_bp(oo.tsumo_bp_by_ura[k]);
                        }
                    }
                    q_adj = ev;
                } else {
                    q_adj = eval_tsumo_bp(oo.tsumo_basic_pts);
                }
            } else if (is_disc_like && face >= 0 && face < 34) {
                // Evaluate exact 4-seat Sashikomi & Deal-In terminal outcomes!
                // When compute_analytical_dealin_table_kernel ran with OorasuDealInSpec enabled,
                // every sampled world's single/double/triple Ron transfer, game-end condition,
                // and rank payoff were already evaluated INSIDE world k before averaging
                // (eliminating Jensen's inequality error from averaging points before rank!).
                const float p_any = fminf(1.0F, di.deal_in_prob[face]);
                const int red_s = (face == 4) ? 0 : ((face == 13) ? 1 : ((face == 22) ? 2 : -1));
                float dealin_ev = cont_base;
                if (di.oorasu_per_world_valid != 0U) {
                    const bool use_r5 = (is_red != 0 && red_s >= 0);
                    const U32 n_term = use_r5 ? di.oorasu_ron_term_worlds_red5[red_s]
                                              : di.oorasu_ron_term_worlds[face];
                    const U32 n_cont = use_r5 ? di.oorasu_ron_cont_worlds_red5[red_s]
                                              : di.oorasu_ron_cont_worlds[face];
                    const U32 n_ron = n_term + n_cont;
                    if (n_ron > 0U) {
                        const float u_term = use_r5 ? di.oorasu_ron_term_util_sum_red5[red_s]
                                                    : di.oorasu_ron_term_util_sum[face];
                        const float u_cont = use_r5 ? di.oorasu_ron_cont_util_sum_red5[red_s]
                                                    : di.oorasu_ron_cont_util_sum[face];
                        dealin_ev = (u_term + 0.65F * u_cont +
                                     0.35F * static_cast<float>(n_cont) * cont_base) /
                            static_cast<float>(n_ron);
                    }
                } else {
                    float p_sum = 0.0F;
                    float u_dealin = 0.0F;
                    for (int r = 0; r < 3; ++r) {
                        const float pr = di.opp_ron_prob[face][r];
                        if (pr <= 1.0e-6F) {
                            continue;
                        }
                        const int opp = (hero + 1 + r) & 3;
                        const float pts_f =
                            (is_red && red_s >= 0 && di.opp_ron_pts_red5[red_s][r] > 0.0F)
                            ? di.opp_ron_pts_red5[red_s][r]
                            : di.opp_ron_pts[face][r];
                        const int pay = static_cast<int>(pts_f + 0.5F) + honba_ron;
                        Scores4 sc = base_sc;
                        add_s4(sc, hero, -pay);
                        add_s4(sc, opp, pay + kyo_pts);
                        const bool ends =
                            oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, opp == dlr);
                        const float tu =
                            rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                        u_dealin += pr * (ends ? tu : (0.65F * tu + 0.35F * cont_base));
                        p_sum += pr;
                    }
                    dealin_ev = (p_sum > 1.0e-6F) ? (u_dealin / p_sum) : cont_base;
                }

                // Continuation if no Ron: exact static Ryukyoku Keiten oracle applies ONLY at
                // haitei (live_wall == 0), conditioned on NO opponent winning on this discard!
                // Bug 3C: for Riichi discards in Oorasu, a non-Ronned Riichi is accepted and
                // deducts the 1,000-pt stick from Hero (while a Ronned Riichi on the Deal-In
                // branch above does NOT pay the 1k stick and keeps `base_sc`).
                const bool is_riichi_disc = (kind == mahcu::token_wire_detail::kKindRiichiDiscard);
                Scores4 safe_sc = base_sc;
                float safe_cont_base = cont_base;
                if (is_riichi_disc) {
                    add_s4(safe_sc, hero, -1000);
                    const float riichi_cur_u =
                        rank_util_payoff(compute_rank_s4(safe_sc, iw_pack, hero), a.payoff);
                    safe_cont_base = 0.5F * riichi_cur_u + 0.5F * qb;
                }
                float safe_ev = safe_cont_base;
                if (oo.live_wall == 0U) {
                    const bool h_ten = (oo.disc_keeps_tenpai[face] != 0U);
                    const float wtot = fmaxf(1.0F, static_cast<float>(di.world_count));
                    U32 cond_sum = 0U;
                    U32 joint_sum = 0U;
                    for (int mask = 0; mask < 8; ++mask) {
                        cond_sum += di.cond_no_ron_tenpai_mask_worlds[face][mask];
                        joint_sum += di.joint_tenpai_mask_worlds[mask];
                    }
                    const float pt0 = static_cast<float>(di.tenpai_opp_worlds[0]) / wtot;
                    const float pt1 = static_cast<float>(di.tenpai_opp_worlds[1]) / wtot;
                    const float pt2 = static_cast<float>(di.tenpai_opp_worlds[2]) / wtot;
                    // Exact expected value over all 8 opponent tenpai bitmasks conditioned on
                    // nobody Ronning `face` (including furiten opponents, who still receive
                    // tenpai payments at Ryukyoku!). Falls back to unconditional joint / marginals
                    // only in synthetic direct unit tests that omit conditional counts.
                    float ryu_u = 0.0F;
                    for (int mask = 0; mask < 8; ++mask) {
                        const float pm = (cond_sum > 0U)
                            ? (static_cast<float>(di.cond_no_ron_tenpai_mask_worlds[face][mask]) /
                               static_cast<float>(cond_sum))
                            : ((joint_sum > 0U)
                                   ? (static_cast<float>(di.joint_tenpai_mask_worlds[mask]) /
                                      static_cast<float>(joint_sum))
                                   : (((mask & 1) ? pt0 : (1.0F - pt0)) *
                                      ((mask & 2) ? pt1 : (1.0F - pt1)) *
                                      ((mask & 4) ? pt2 : (1.0F - pt2))));
                        if (pm <= 1.0e-7F) {
                            continue;
                        }
                        int full_m = (h_ten ? (1 << hero) : 0);
                        for (int r = 0; r < 3; ++r) {
                            if ((mask >> r) & 1) {
                                full_m |= (1 << ((hero + 1 + r) & 3));
                            }
                        }
                        const int n_ten = __popc(static_cast<U32>(full_m));
                        Scores4 sc = safe_sc;
                        if (n_ten > 0 && n_ten < 4) {
                            const int gain = 3000 / n_ten;
                            const int loss = 3000 / (4 - n_ten);
                            sc.s0 += ((full_m & 1) != 0) ? gain : -loss;
                            sc.s1 += ((full_m & 2) != 0) ? gain : -loss;
                            sc.s2 += ((full_m & 4) != 0) ? gain : -loss;
                            sc.s3 += ((full_m & 8) != 0) ? gain : -loss;
                        }
                        const bool dlr_ten = (((full_m >> dlr) & 1) != 0);
                        const bool ends =
                            oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, dlr_ten);
                        const float tu =
                            rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                        ryu_u += pm * (ends ? tu : (0.70F * tu + 0.30F * safe_cont_base));
                    }
                    safe_ev = ryu_u;
                }
                q_adj = p_any * dealin_ev + (1.0F - p_any) * safe_ev;
            } else {
                // Pass / Call in Oorasu: preserve exact continuation EV
                q_adj = cont_base;
            }
        }
        s_q[tid] = q_adj;
        a.q_r3_out[tid] = q_adj;
    }
    __syncthreads();

    if (tid == 0) {
        int cert_top_i = -1;
        int cert_bot_i = -1;
        for (int i = 0; i < A; ++i) {
            if (s_cert[i] == static_cast<std::uint8_t>(AgariCert::CertTop) && cert_top_i < 0) {
                cert_top_i = i;
            }
            if (s_cert[i] == static_cast<std::uint8_t>(AgariCert::CertBottom) && cert_bot_i < 0) {
                cert_bot_i = i;
            }
        }
        if (cert_top_i >= 0) {
            for (int i = 0; i < A; ++i) {
                a.sigma_r3_out[i] = (i == cert_top_i) ? 1.0F : 0.0F;
            }
            const int best_mahcu =
                (a.desc_i8 != nullptr) ? static_cast<int>(a.desc_i8[cert_top_i * 16]) : cert_top_i;
            a.meta4_out[0] = static_cast<float>(cert_top_i);
            a.meta4_out[1] = static_cast<float>(best_mahcu);
            a.meta4_out[2] = s_q[cert_top_i];
            a.meta4_out[3] = is_oorasu ? 1.0F : 0.0F;
            return;
        }
        const int suppress_i = (A >= 2) ? cert_bot_i : -1;

        float mp = s_logpi[0];
        float me = s_logeq[0];
        for (int i = 1; i < A; ++i) {
            mp = fmaxf(mp, s_logpi[i]);
            me = fmaxf(me, s_logeq[i]);
        }
        float sp = 0.0F;
        float se = 0.0F;
        for (int i = 0; i < A; ++i) {
            sp += expf(s_logpi[i] - mp);
            se += expf(s_logeq[i] - me);
        }
        const float lzp = mp + logf(fmaxf(sp, 1.0e-30F));
        const float lze = me + logf(fmaxf(se, 1.0e-30F));

        const float eff_tau = (is_oorasu && a.oorasu_tau >= 0.0F) ? a.oorasu_tau : a.tau;
        const float eff_beta = (is_oorasu && a.oorasu_tau == 0.0F) ? 0.0F : fmaxf(0.0F, a.beta);
        const float tb = eff_tau + eff_beta;
        const bool use_reg = (tb > 1.0e-5F);
        const float w_pi = use_reg ? (eff_tau / tb) : 0.0F;
        const float w_eq = use_reg ? (eff_beta / tb) : 0.0F;
        const float inv_tb = use_reg ? (1.0F / tb) : 0.0F;

        float mx = -1.0e30F;
        int best_i = (suppress_i == 0) ? 1 : 0;
        for (int i = 0; i < A; ++i) {
            if (i == suppress_i) {
                continue;
            }
            const float sc = use_reg
                ? (w_pi * (s_logpi[i] - lzp) + w_eq * (s_logeq[i] - lze) + s_q[i] * inv_tb)
                : s_q[i];
            if (sc > mx) {
                mx = sc;
                best_i = i;
            }
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            if (i == suppress_i) {
                a.sigma_r3_out[i] = 0.0F;
                continue;
            }
            const float sc = use_reg
                ? (w_pi * (s_logpi[i] - lzp) + w_eq * (s_logeq[i] - lze) + s_q[i] * inv_tb)
                : (s_q[i] * 100.0F);
            const float m_use = use_reg ? mx : (mx * 100.0F);
            const float e = expf(fmaxf(-60.0F, sc - m_use));
            a.sigma_r3_out[i] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / fmaxf(sm, 1.0e-30F);
        for (int i = 0; i < A; ++i) {
            a.sigma_r3_out[i] *= inv_sm;
        }
        const float v_god = use_reg ? (tb * (mx + logf(fmaxf(sm, 1.0e-30F)))) : s_q[best_i];
        const int best_mahcu =
            (a.desc_i8 != nullptr) ? static_cast<int>(a.desc_i8[best_i * 16]) : best_i;
        a.meta4_out[0] = static_cast<float>(best_i);
        a.meta4_out[1] = static_cast<float>(best_mahcu);
        a.meta4_out[2] = v_god;
        a.meta4_out[3] = is_oorasu ? 1.0F : 0.0F;
    }
}

// Kernel 3: Fill root actions for M_r surviving candidates tiled over K_r Paired-CRN worlds.
__global__ void __launch_bounds__(256, 4) v72_r4_fill_root_actions_kernel(
    const std::int32_t* cand_mahcu,
    std::int32_t* actions_out,
    int m_actions,
    int k_worlds
) {
    const int lane = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (lane >= m_actions * k_worlds) {
        return;
    }
    const int m = lane / k_worlds;
    actions_out[lane] = cand_mahcu[m];
}

// Kernel 4: Compact descriptors + dynamic max_evlen for Rung-4 rollout wave.
struct R4CompactArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* ev_lens = nullptr;
    const std::uint8_t* latch_done = nullptr;  // [lanes]
    const std::uint8_t* roll_done = nullptr;  // [lanes]
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc2 = nullptr;
    int lanes = 0;
    U32 cap_cands = 0U;
};

__global__ void __launch_bounds__(256, 4) v72_r4_extract_roll_done_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* roll_done_out,
    int lanes
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= lanes) {
        return;
    }
    roll_done_out[g] = (meta[g].done != 0U) ? 1U : 0U;
}

__global__ void __launch_bounds__(128, 6) v72_r4_compact_desc_kernel(R4CompactArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.lanes) {
        return;
    }
    // Short-circuit terminated or latched lanes BEFORE counting or atomicAdd so all-86/87
    // reset legal masks on finished Oorasu lanes can never overflow cap_cands or corrupt live lanes.
    if ((a.latch_done != nullptr && a.latch_done[g] != 0U) ||
        (a.roll_done != nullptr && a.roll_done[g] != 0U)) {
        if (lane == 0) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        }
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxAct) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok =
            (act < kMaxAct) && (a.dense_desc[(static_cast<Sz>(g) * kMaxAct + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        base = (lc > 0U) ? atomicAdd(&a.d_tc2[0], lc) : 0U;
        if (a.ev_lens != nullptr) {
            const int ev = a.ev_lens[g];
            if (ev > 0) {
                atomicMax(&a.d_tc2[1], static_cast<U32>(ev));
            }
        }
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
        prefix += c[p];
    }
}

// Kernel 5: Pick greedy / temperature continuation action per rollout lane from v7.2-Fast logits.
// Optional executable continuation policy tilt (bounded +/- log 2 = 0.693147F, Frontier §2.3):
//   policy_tilt == 0: neutral
//   policy_tilt == 1: safety-tilt (discourages aggressive meld/riichi by -log 2)
//   policy_tilt == 2: value-tilt  (encourages meld/riichi by +log 2)
struct R4PickArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_c = nullptr;
    const U32* offs = nullptr;
    const std::uint8_t* lc = nullptr;
    std::int32_t* acts_out = nullptr;
    const mahcu::LaneRolloutMeta* meta = nullptr;  // hero-only tilt guard + CRN seat key
    const int* world_idx_orig = nullptr;  // [k_worlds] canonical world indices for CRN RNG
    int lanes = 0;
    int k_worlds = 0;
    int ply_idx = 0;
    float inv_temp = 0.0F;
    U64 rng_seed = 0ULL;
    int policy_tilt = 0;
    int hero_seat = 0;
};

__device__ __forceinline__ float r4_tilt_bias(const std::int8_t* d_row, int tilt) noexcept {
    if (tilt == 0 || d_row == nullptr) {
        return 0.0F;
    }
    const int kind = static_cast<int>(d_row[mahcu::token_wire_detail::kActionKind]);
    const bool is_aggr = (kind == mahcu::token_wire_detail::kKindRiichiDiscard) ||
        (kind >= mahcu::token_wire_detail::kKindChi &&
         kind <= mahcu::token_wire_detail::kKindKakan);
    if (!is_aggr) {
        return 0.0F;
    }
    constexpr float kLog2 = 0.69314718F;
    return (tilt == 1) ? -kLog2 : kLog2;
}

__global__ void __launch_bounds__(256, 4) v72_r4_pick_actions_kernel(R4PickArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.lanes) {
        return;
    }
    const int n = static_cast<int>(a.lc[g]);
    if (n <= 0) {
        a.acts_out[g] = 0;
        return;
    }
    const U32 off = a.offs[g];
    const float* lg = a.logits + off;
    const std::int8_t* dc_base = a.desc_c + static_cast<Sz>(off) * 16U;
    // Apply continuation portfolio tilt strictly on HERO turns (opponents stay neutral tilt=0!).
    const int eff_tilt =
        (a.policy_tilt != 0 &&
         (a.meta == nullptr || (static_cast<int>(a.meta[g].current_player) & 3) == a.hero_seat))
        ? a.policy_tilt
        : 0;
    int chosen = 0;
    if (a.inv_temp <= 0.0F) {
        float best = lg[0] + r4_tilt_bias(dc_base, eff_tilt);
        for (int i = 1; i < n; ++i) {
            const float sc = lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt);
            if (sc > best) {
                best = sc;
                chosen = i;
            }
        }
    } else {
        float mx = (lg[0] + r4_tilt_bias(dc_base, eff_tilt)) * a.inv_temp;
        for (int i = 1; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            mx = fmaxf(mx, sc);
        }
        float sm = 0.0F;
        for (int i = 0; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            sm += __expf(sc - mx);
        }
        // Hash CRN rollout sampling strictly by canonical (rng_seed, world_idx_orig, ply_idx, seat)
        // so all candidate actions m=0..M-1 sharing world k draw identical opponent stochastic moves.
        const int local_k = (a.k_worlds > 0) ? (g % a.k_worlds) : g;
        const int canon_w = (a.world_idx_orig != nullptr) ? a.world_idx_orig[local_k] : local_k;
        const int seat = (a.meta != nullptr) ? (static_cast<int>(a.meta[g].current_player) & 3) : 0;
        const U64 h = r4_sm64(
            r4_sm64(a.rng_seed) ^
            r4_sm64(static_cast<U64>(canon_w) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
            r4_sm64((static_cast<U64>(a.ply_idx) << 8U) | static_cast<U64>(seat))
        );
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) * sm;
        float acc = 0.0F;
        chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            acc += __expf(sc - mx);
            if (u <= acc) {
                chosen = i;
                break;
            }
        }
    }
    a.acts_out[g] = static_cast<std::int32_t>(dc_base[static_cast<Sz>(chosen) * 16U]);
}

// Kernel 5b: Latch newly kyoku-settled rollout lanes (done != 0 || round/honba changed) or all
// remaining lanes at D_max (`force_all != 0`) into preallocated leaf buffers (1 warp/lane, STACK: 0).
struct R4LatchArgs {
    const std::uint16_t* roll_priv = nullptr;  // [lanes, 39 * 144]
    const mahcu::LaneRolloutMeta* roll_meta = nullptr;  // [lanes]
    const U32* roll_ev = nullptr;  // optional [lanes, 72]
    const std::int32_t* roll_evl = nullptr;  // optional [lanes]
    std::uint16_t* latched_priv = nullptr;  // [lanes, 39 * 144]
    mahcu::LaneRolloutMeta* latched_meta = nullptr;  // [lanes]
    U32* latched_ev = nullptr;  // optional [lanes, 72]
    std::int32_t* latched_evl = nullptr;  // optional [lanes]
    std::uint8_t* lane_latched = nullptr;  // [lanes]
    U32* latch_stats2 = nullptr;  // [2]: {latched_cnt, max_latched_evlen}
    int lanes = 0;
    int root_round = 0;
    int root_honba = 0;
    int force_all = 0;
};

__global__ void __launch_bounds__(128, 4) v72_r4_latch_kyoku_end_kernel(R4LatchArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.lanes || a.lane_latched[g] != 0U) {
        return;
    }
    const mahcu::LaneRolloutMeta& m = a.roll_meta[g];
    const bool settled = (a.force_all != 0) || (m.done != 0U) ||
        (static_cast<int>(m.round) != a.root_round) || (m.honba != a.root_honba);
    if (!settled) {
        return;
    }
    // 39 * 144 * sizeof(uint16_t) = 11232 bytes = 702 exact 16-byte uint4 vectors per lane.
    constexpr int kPrivVec4 = (kV72PrivWireFloats * 2) / 16;
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.roll_priv + static_cast<Sz>(g) * static_cast<Sz>(kV72PrivWireFloats)
    );
    auto* dst_u4 = reinterpret_cast<uint4*>(
        a.latched_priv + static_cast<Sz>(g) * static_cast<Sz>(kV72PrivWireFloats)
    );
    for (int i = lane; i < kPrivVec4; i += 32) {
        dst_u4[i] = src_u4[i];
    }
    if (a.roll_ev != nullptr && a.latched_ev != nullptr && a.roll_evl != nullptr &&
        a.latched_evl != nullptr) {
        const int raw_ev = a.roll_evl[g];
        const int ev_c = (raw_ev < 0) ? 0 : ((raw_ev > kV72MaxEvents) ? kV72MaxEvents : raw_ev);
        const Sz ev_base = static_cast<Sz>(g) * static_cast<Sz>(kV72MaxEvents);
        for (int t = lane; t < ev_c; t += 32) {
            a.latched_ev[ev_base + static_cast<Sz>(t)] = a.roll_ev[ev_base + static_cast<Sz>(t)];
        }
        if (lane == 0) {
            a.latched_evl[g] = ev_c;
            if (ev_c > 0 && a.latch_stats2 != nullptr) {
                atomicMax(&a.latch_stats2[1], static_cast<U32>(ev_c));
            }
        }
    }
    if (lane == 0) {
        a.latched_meta[g] = m;
        a.lane_latched[g] = 1U;
        if (a.latch_stats2 != nullptr) {
            atomicAdd(&a.latch_stats2[0], 1U);
        }
    }
}

// Kernel 6: Evaluate exact terminal / PrivQCritic 4-seat leaf utility for hero_seat (STACK: 0).
struct R4LeafArgs {
    const mahcu::LaneRolloutMeta* meta = nullptr;
    const float* rank4_logits = nullptr;  // [lanes, 4, 4]
    float* leaf_util_out = nullptr;  // [lanes]
    V72PayoffVec payoff{};
    int lanes = 0;
    int hero_seat = 0;
};

__global__ void __launch_bounds__(256, 4) v72_r4_eval_leaf_utility_kernel(R4LeafArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.lanes) {
        return;
    }
    const mahcu::LaneRolloutMeta& m = a.meta[g];
    if (m.done != 0U) {
        const Scores4 sc{m.scores[0], m.scores[1], m.scores[2], m.scores[3]};
        const U32 iw = static_cast<U32>(m.init_wind[0] & 3U) |
            (static_cast<U32>(m.init_wind[1] & 3U) << 8U) |
            (static_cast<U32>(m.init_wind[2] & 3U) << 16U) |
            (static_cast<U32>(m.init_wind[3] & 3U) << 24U);
        const int rk = compute_rank_s4(sc, iw, a.hero_seat & 3);
        a.leaf_util_out[g] = rank_util_payoff(rk, a.payoff);
        return;
    }
    const int cur = static_cast<int>(m.current_player) & 3;
    const int rel = ((a.hero_seat & 3) - cur + 4) & 3;
    const float* l4 = a.rank4_logits + (static_cast<Sz>(g) * 4U + static_cast<Sz>(rel)) * 4U;
    const float mx = fmaxf(fmaxf(l4[0], l4[1]), fmaxf(l4[2], l4[3]));
    const float e0 = __expf(l4[0] - mx);
    const float e1 = __expf(l4[1] - mx);
    const float e2 = __expf(l4[2] - mx);
    const float e3 = __expf(l4[3] - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    a.leaf_util_out[g] =
        inv * (e0 * a.payoff.u[0] + e1 * a.payoff.u[1] + e2 * a.payoff.u[2] + e3 * a.payoff.u[3]);
}

// Kernel 7a: Initialize Bayesian log-likelihoods with hard -INFINITY on invalid Riichi worlds
// and optional Partial-History Residual prior-delta baseline on valid worlds.
struct BayesInitLlArgs {
    const std::uint8_t* world_valid_opt = nullptr;  // [k_pool]
    const float* prior_delta_opt = nullptr;  // [k_pool]: -delta_log_q(w_k) for valid worlds
    float* ll_out = nullptr;  // [k_pool]
    int k_pool = 0;
};

__global__ void __launch_bounds__(256, 4) v72_r34_bayes_init_ll_kernel(BayesInitLlArgs a) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.k_pool) {
        return;
    }
    const bool invalid = (a.world_valid_opt != nullptr && a.world_valid_opt[k] == 0U);
    if (invalid) {
        a.ll_out[k] = -INFINITY;
        return;
    }
    const float d0 = (a.prior_delta_opt != nullptr && isfinite(a.prior_delta_opt[k]))
        ? a.prior_delta_opt[k]
        : 0.0F;
    a.ll_out[k] = d0;
}

// Kernel 7b: Accumulate OOD-smoothed opponent-action log-likelihoods from batched v7.2-Fast logits.
struct BayesAccumLlArgs {
    const float* logits = nullptr;  // [total_cands]
    const std::int8_t* desc_c = nullptr;  // [total_cands, 16]
    const U32* offs = nullptr;  // [rows]
    const std::uint8_t* lc = nullptr;  // [rows]
    const std::int32_t* target_act = nullptr;  // [rows]
    const int* world_idx = nullptr;  // [rows]
    float* ll_io = nullptr;  // [k_pool]
    int rows = 0;
    float eps_opp = 0.05F;
};

__global__ void __launch_bounds__(256, 4) v72_r34_bayes_accum_ll_kernel(BayesAccumLlArgs a) {
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= a.rows) {
        return;
    }
    const int widx = a.world_idx[r];
    if (!isfinite(a.ll_io[widx])) {
        return;
    }
    const int n = static_cast<int>(a.lc[r]);
    if (n <= 0) {
        return;
    }
    const U32 off = a.offs[r];
    const float* lg = a.logits + off;
    const std::int8_t* dc = a.desc_c + static_cast<Sz>(off) * 16U;
    const int tgt = a.target_act[r];

    float mx = lg[0];
    int tgt_pos = -1;
    for (int i = 0; i < n; ++i) {
        mx = fmaxf(mx, lg[i]);
        if (static_cast<int>(dc[static_cast<Sz>(i) * 16U]) == tgt) {
            tgt_pos = i;
        }
    }
    float sm = 0.0F;
    for (int i = 0; i < n; ++i) {
        sm += __expf(fmaxf(-60.0F, lg[i] - mx));
    }
    const float p_raw =
        (tgt_pos >= 0) ? (__expf(fmaxf(-60.0F, lg[tgt_pos] - mx)) / fmaxf(sm, 1.0e-30F)) : 0.0F;
    const float eps = fminf(fmaxf(a.eps_opp, 1.0e-6F), 0.999F);
    const float p_smooth = (1.0F - eps) * p_raw + eps / static_cast<float>(n);
    const float ll_ev = logf(fmaxf(p_smooth, 1.0e-12F));
    atomicAdd(&a.ll_io[widx], ll_ev);
}

// Kernel 7c: 1-warp 12-step bisection ESS auto-tempering kernel (STACK: 0, <15 us).
// Hard-excludes non-finite (-INFINITY) invalid worlds and finds beta* in [0, 1] maximizing beta
// subject to ESS(beta*) >= ess_floor * K_valid (so invalid Riichi worlds can NEVER resurrect!).
struct BayesTemperArgs {
    const float* ll = nullptr;  // [k_pool]
    float* weights_out = nullptr;  // [k_pool]
    float* meta2_out = nullptr;  // [2]: {beta_star, ess_ratio}
    int k_pool = 0;
    float ess_floor = 0.45F;
};

__device__ __forceinline__ float warp_reduce_sum_r34(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32_r34(int v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_r34(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__global__ void __launch_bounds__(32, 1) v72_r34_bayes_temper_kernel(BayesTemperArgs a) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int K = a.k_pool;
    if (K <= 0) {
        if (lane == 0 && a.meta2_out != nullptr) {
            a.meta2_out[0] = 0.0F;
            a.meta2_out[1] = 1.0F;
        }
        return;
    }
    float lmax = -INFINITY;
    int valid_lane = 0;
    for (int k = lane; k < K; k += 32) {
        const float v = a.ll[k];
        if (isfinite(v)) {
            lmax = fmaxf(lmax, v);
            ++valid_lane;
        }
    }
    lmax = warp_reduce_max_r34(lmax);
    const int k_valid = warp_reduce_sum_i32_r34(valid_lane);
    if (k_valid <= 0 || !isfinite(lmax)) {
        for (int k = lane; k < K; k += 32) {
            a.weights_out[k] = 0.0F;
        }
        if (lane == 0 && a.meta2_out != nullptr) {
            a.meta2_out[0] = 0.0F;
            a.meta2_out[1] = 0.0F;
        }
        return;
    }

    const float inv_kv = 1.0F / static_cast<float>(k_valid);
    const float floor_r = fminf(fmaxf(a.ess_floor, 1.0e-4F), 1.0F);

    auto eval_ess_ratio = [&](float beta, float& se_out) -> float {
        float se = 0.0F;
        float se2 = 0.0F;
        for (int k = lane; k < K; k += 32) {
            const float v = a.ll[k];
            if (!isfinite(v)) {
                continue;
            }
            const float e = expf(fmaxf(-80.0F, beta * (v - lmax)));
            se += e;
            se2 += e * e;
        }
        se = warp_reduce_sum_r34(se);
        se2 = warp_reduce_sum_r34(se2);
        se_out = se;
        const float ess = (se2 > 1.0e-30F) ? ((se * se) / se2) : static_cast<float>(k_valid);
        return ess * inv_kv;
    };

    float se_star = static_cast<float>(k_valid);
    float beta_star = 1.0F;
    float ess_r = eval_ess_ratio(1.0F, se_star);
    if (ess_r < floor_r) {
        float lo = 0.0F;
        float hi = 1.0F;
#pragma unroll
        for (int it = 0; it < 12; ++it) {
            const float mid = 0.5F * (lo + hi);
            float tmp_se = 0.0F;
            const float mid_r = eval_ess_ratio(mid, tmp_se);
            if (mid_r >= floor_r) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        beta_star = lo;
        ess_r = eval_ess_ratio(beta_star, se_star);
    }

    const float inv_se = 1.0F / fmaxf(se_star, 1.0e-30F);
    for (int k = lane; k < K; k += 32) {
        const float v = a.ll[k];
        a.weights_out[k] =
            isfinite(v) ? (expf(fmaxf(-80.0F, beta_star * (v - lmax))) * inv_se) : 0.0F;
    }
    if (lane == 0 && a.meta2_out != nullptr) {
        a.meta2_out[0] = beta_star;
        a.meta2_out[1] = ess_r;
    }
}

struct BayesCritEvent {
    int opp = -1;
    int hist_idx = -1;  // rollback target index (i_r for Riichi, i_d for non-Riichi discard)
    int tile37 = -1;
    int target_mahcu_act = -1;
    bool is_riichi_decl = false;
    bool is_tsumogiri = false;
    int priority = 0;
    mahcu::State pre_state{};
};

// Roll back `root_state` purely on public history to immediately BEFORE `rollback_idx`.
// Returns false if rollback is not causally exact (e.g. history overflow or intervening Kakan).
bool rollback_public_state_to(
    const mahcu::State& root_state,
    int rollback_idx,
    mahcu::State& out
) noexcept {
    const int rstep = static_cast<int>(root_state.round.round_step);
    if (root_state.round.history_overflow || rollback_idx < 0 || rollback_idx >= rstep ||
        rstep > mahcu::kActionHistoryLength) {
        return false;
    }
    int disc_pop[4] = {0, 0, 0, 0};
    int meld_pop[4] = {0, 0, 0, 0};
    int kan_pop[4] = {0, 0, 0, 0};
    bool riichi_pop[4] = {false, false, false, false};
    int extra_draws = 0;
    // If rollback_idx starts on kActionRiichi, rollback_idx + 1 is the same-turn Riichi discard
    // (zero additional draw between rollback_idx and rollback_idx + 1).
    const int first_disc_idx =
        (static_cast<int>(root_state.round.action_history[1][rollback_idx]) == mahcu::kActionRiichi)
        ? (rollback_idx + 1)
        : rollback_idx;

    for (int j = rollback_idx; j < rstep; ++j) {
        const int p = static_cast<int>(root_state.round.action_history[0][j]);
        const int act = static_cast<int>(root_state.round.action_history[1][j]);
        const int tsu = static_cast<int>(root_state.round.action_history[2][j]);
        if (p < 0 || p >= 4) {
            return false;
        }
        if (tsu >= 0) {
            ++disc_pop[p];
            if (j > first_disc_idx) {
                ++extra_draws;
            }
        } else if (act == mahcu::kActionRiichi) {
            riichi_pop[p] = true;
        } else if (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) {
            ++meld_pop[p];
            if (act == mahcu::kActionOpenKan) {
                ++kan_pop[p];
            }
            // Calls precede their own discard in action_history and replace one normal draw;
            // keep signed so Call (-1) cancels its subsequent discard (+1) cleanly.
            --extra_draws;
        } else if (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri) {
            // Self-kan: reject Kakan (would require restoring Pon meld word cleanly)
            const int kf = act - mahcu::kTileTypesWithRed;
            const int mc = static_cast<int>(root_state.players.meld_counts[p]);
            bool found_ankan = false;
            for (int m = mc - 1; m >= 0; --m) {
                const mahcu::u16 mw = root_state.players.melds[p][m];
                if (!mahcu::meld_is_empty(mw) && mahcu::meld_target_type(mw) == kf &&
                    mahcu::meld_is_closed_kan(mw)) {
                    found_ankan = true;
                    break;
                }
            }
            if (!found_ankan) {
                return false;
            }
            ++meld_pop[p];
            ++kan_pop[p];
        } else {
            return false;
        }
    }
    // Account for Hero's pending turn draw at root_state (not yet recorded in action_history;
    // also cancels -1 from OpenKan+Rinshan and restores +1 on Ankan+Rinshan).
    if (root_state.round.target < 0 && root_state.round.last_draw >= 0) {
        ++extra_draws;
    }

    for (int p = 0; p < 4; ++p) {
        if (disc_pop[p] > static_cast<int>(root_state.players.discard_counts[p]) ||
            meld_pop[p] > static_cast<int>(root_state.players.meld_counts[p]) ||
            kan_pop[p] > static_cast<int>(root_state.players.n_kan[p])) {
            return false;
        }
    }

    out = root_state;
    const int root_hero = static_cast<int>(root_state.current_player) & 3;
    int total_kan_pop = 0;
    for (int p = 0; p < 4; ++p) {
        // NEVER leak ground-truth future furiten/waits or hidden opponent hands from root_state!
        out.players.furiten_by_discard[p] = false;
        out.players.furiten_by_pass[p] = false;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            out.players.can_win[p][f] = false;
        }
        if (p != root_hero) {
            mahcu::i8 zero37[mahcu::kTileTypesWithRed]{};
            mahcu::set_player_hand(out.players, p, zero37);
        }

        const int old_dc = static_cast<int>(out.players.discard_counts[p]);
        const int new_dc = old_dc - disc_pop[p];
        for (int i = new_dc; i < old_dc && i < mahcu::kMaxRiverTiles; ++i) {
            out.players.river[p][i] = mahcu::kEmptyRiver;
        }
        out.players.discard_counts[p] = static_cast<mahcu::i8>(new_dc);

        const int old_mc = static_cast<int>(out.players.meld_counts[p]);
        const int new_mc = old_mc - meld_pop[p];
        for (int m = new_mc; m < old_mc && m < mahcu::kMaxMelds; ++m) {
            out.players.melds[p][m] = mahcu::kEmptyMeld;
        }
        out.players.meld_counts[p] = static_cast<mahcu::i8>(new_mc);
        out.players.n_kan[p] =
            static_cast<mahcu::i8>(static_cast<int>(out.players.n_kan[p]) - kan_pop[p]);
        total_kan_pop += kan_pop[p];

        bool concealed = true;
        for (int m = 0; m < new_mc && m < mahcu::kMaxMelds; ++m) {
            if (!mahcu::meld_is_empty(out.players.melds[p][m]) &&
                !mahcu::meld_is_closed_kan(out.players.melds[p][m])) {
                concealed = false;
                break;
            }
        }
        out.players.is_hand_concealed[p] = concealed;

        if (riichi_pop[p]) {
            if (out.players.riichi[p]) {
                out.round.score[p] += mahcu::kRiichiBetScore;
                if (out.round.kyotaku > 0) {
                    out.round.kyotaku = static_cast<mahcu::i8>(out.round.kyotaku - 1);
                }
            }
            out.players.riichi[p] = false;
            out.players.riichi_declared[p] = false;
            out.players.ippatsu[p] = false;
            out.players.double_riichi[p] = false;
        }
    }

    if (total_kan_pop > 0) {
        const int old_kd = static_cast<int>(out.round.n_kan_doras);
        const int new_kd = std::max(0, old_kd - total_kan_pop);
        for (int d = new_kd + 1; d < mahcu::kMaxDoraIndicators; ++d) {
            out.round.dora_indicators[d] = -1;
            out.round.ura_dora_indicators[d] = -1;
        }
        out.round.n_kan_doras = static_cast<mahcu::i8>(new_kd);
        out.round.last_deck_ix = static_cast<mahcu::i8>(
            std::max<int>(mahcu::kDeadWallTiles, out.round.last_deck_ix - total_kan_pop)
        );
    }
    out.round.next_deck_ix = std::min<mahcu::i32>(
        mahcu::kFirstDrawIndex,
        out.round.next_deck_ix + std::max(0, extra_draws)
    );
    for (int j = rollback_idx; j < rstep; ++j) {
        out.round.action_history[0][j] = -1;
        out.round.action_history[1][j] = -1;
        out.round.action_history[2][j] = -1;
    }
    out.round.round_step = rollback_idx;
    out.round.target = -1;
    out.round.draw_next = false;
    out.round.kan_declared = false;
    out.round.can_after_kan = false;
    out.round.can_robbing_kan = false;
    out.round.is_haitei = false;
    out.terminated = false;
    out.truncated = false;
    return true;
}

// Construct public state H_post(ev) immediately after applying ONLY event `ev` onto `ev.pre_state`,
// so H_pre(ev) and H_post(ev) differ strictly by `ev` (exact telescoping residual for B1_CD1).
void build_bayes_post_event_state(
    const BayesCritEvent& ev,
    const mahcu::State& root_state,
    mahcu::State& post_out
) noexcept {
    post_out = ev.pre_state;
    const int opp = ev.opp & 3;
    if (ev.is_riichi_decl) {
        if (post_out.round.round_step < mahcu::kActionHistoryLength) {
            const int rs = post_out.round.round_step++;
            post_out.round.action_history[0][rs] = static_cast<mahcu::i8>(opp);
            post_out.round.action_history[1][rs] = static_cast<mahcu::i8>(mahcu::kActionRiichi);
            post_out.round.action_history[2][rs] = -1;
        }
        if (root_state.players.riichi[opp]) {
            post_out.round.score[opp] -= mahcu::kRiichiBetScore;
            post_out.round.kyotaku = static_cast<mahcu::i8>(post_out.round.kyotaku + 1);
            post_out.players.riichi[opp] = true;
            post_out.players.riichi_declared[opp] = false;
        } else {
            post_out.players.riichi[opp] = false;
            post_out.players.riichi_declared[opp] = true;
        }
        post_out.players.double_riichi[opp] = root_state.players.double_riichi[opp];
        post_out.players.ippatsu[opp] = true;
    }
    const int dc = static_cast<int>(post_out.players.discard_counts[opp]);
    if (dc >= 0 && dc < mahcu::kMaxRiverTiles && ev.tile37 >= 0 &&
        ev.tile37 < mahcu::kTileTypesWithRed) {
        post_out.players.river[opp][dc] =
            mahcu::river_pack_discard(ev.tile37, ev.is_tsumogiri, ev.is_riichi_decl);
        post_out.players.discard_counts[opp] = static_cast<mahcu::i8>(dc + 1);
    }
    if (post_out.round.round_step < mahcu::kActionHistoryLength && ev.tile37 >= 0 &&
        ev.tile37 < mahcu::kTileTypesWithRed) {
        const int rs = post_out.round.round_step++;
        post_out.round.action_history[0][rs] = static_cast<mahcu::i8>(opp);
        post_out.round.action_history[1][rs] = static_cast<mahcu::i8>(ev.tile37);
        post_out.round.action_history[2][rs] = ev.is_tsumogiri ? 1 : 0;
    }
}

void prepare_bayes_hero_public_state(mahcu::State& st, int hero_seat) noexcept {
    const int hero = hero_seat & 3;
    st.current_player = static_cast<mahcu::i8>(hero);
    st.round.target = -1;
    st.round.last_draw = -1;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st.legal_action_mask[a] = 0U;
        st.players.legal_action_mask[hero][a] = 0U;
    }
    st.legal_action_mask[mahcu::kActionPass] = 1U;
    st.players.legal_action_mask[hero][mahcu::kActionPass] = 1U;
}

std::vector<BayesCritEvent> select_causal_bayes_events(
    const mahcu::State& root_state,
    int hero_seat,
    int max_events
) {
    std::vector<BayesCritEvent> out;
    const int rstep = static_cast<int>(root_state.round.round_step);
    const int cap_ev = std::clamp(max_events, 1, 3);
    if (root_state.round.history_overflow || rstep <= 0 || rstep > mahcu::kActionHistoryLength) {
        return out;
    }
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero_seat + rel) & 3;
        bool added = false;

        // Priority 1: Riichi declaration discard (100% frozen concealed hand since declaration!).
        if (root_state.players.riichi[opp] && root_state.players.meld_counts[opp] == 0) {
            int i_r = -1;
            for (int j = 0; j + 1 < rstep; ++j) {
                if (static_cast<int>(root_state.round.action_history[0][j]) == opp &&
                    static_cast<int>(root_state.round.action_history[1][j]) ==
                        mahcu::kActionRiichi) {
                    i_r = j;
                    break;
                }
            }
            if (i_r >= 0 && i_r + 1 < rstep &&
                static_cast<int>(root_state.round.action_history[0][i_r + 1]) == opp &&
                static_cast<int>(root_state.round.action_history[2][i_r + 1]) >= 0) {
                const int tile_d = static_cast<int>(root_state.round.action_history[1][i_r + 1]);
                const bool tsu =
                    (static_cast<int>(root_state.round.action_history[2][i_r + 1]) == 1);
                bool frozen_ok = (tile_d >= 0 && tile_d < mahcu::kTileTypesWithRed);
                for (int j = i_r + 2; j < rstep && frozen_ok; ++j) {
                    if (static_cast<int>(root_state.round.action_history[0][j]) == opp) {
                        if (static_cast<int>(root_state.round.action_history[2][j]) != 1) {
                            frozen_ok = false;
                        }
                    }
                }
                if (frozen_ok) {
                    BayesCritEvent ev{};
                    ev.opp = opp;
                    ev.hist_idx = i_r;
                    ev.tile37 = tile_d;
                    ev.is_riichi_decl = true;
                    ev.is_tsumogiri = tsu;
                    ev.target_mahcu_act = tsu ? mahcu::kActionRiichiTsumogiri
                                              : (mahcu::kActionRiichiDiscardFirst + tile_d);
                    ev.priority = 300;
                    if (rollback_public_state_to(root_state, i_r, ev.pre_state)) {
                        out.push_back(std::move(ev));
                        added = true;
                    }
                }
            }
        }

        // Priority 2: Non-Riichi opponent's most recent discard (0 intermediate draws, <=12 plies).
        if (!added && !root_state.players.riichi[opp]) {
            int i_last = -1;
            for (int j = rstep - 1; j >= 0; --j) {
                if (static_cast<int>(root_state.round.action_history[0][j]) == opp) {
                    i_last = j;
                    break;
                }
            }
            if (i_last >= 0 && (rstep - 1 - i_last) <= 12 &&
                static_cast<int>(root_state.round.action_history[2][i_last]) >= 0) {
                const int tile_d = static_cast<int>(root_state.round.action_history[1][i_last]);
                const bool tsu =
                    (static_cast<int>(root_state.round.action_history[2][i_last]) == 1);
                const bool just_riichi =
                    (i_last > 0 &&
                     static_cast<int>(root_state.round.action_history[0][i_last - 1]) == opp &&
                     static_cast<int>(root_state.round.action_history[1][i_last - 1]) ==
                         mahcu::kActionRiichi);
                if (tile_d >= 0 && tile_d < mahcu::kTileTypesWithRed) {
                    BayesCritEvent ev{};
                    ev.opp = opp;
                    ev.hist_idx = just_riichi ? (i_last - 1) : i_last;
                    ev.tile37 = tile_d;
                    ev.is_riichi_decl = just_riichi;
                    ev.is_tsumogiri = tsu;
                    if (just_riichi) {
                        ev.target_mahcu_act = tsu ? mahcu::kActionRiichiTsumogiri
                                                  : (mahcu::kActionRiichiDiscardFirst + tile_d);
                        ev.priority = 280;
                    } else {
                        ev.target_mahcu_act = tsu ? mahcu::kActionTsumogiri : tile_d;
                        ev.priority =
                            tsu ? (100 - (rstep - 1 - i_last)) : (200 - (rstep - 1 - i_last));
                    }
                    if (rollback_public_state_to(root_state, ev.hist_idx, ev.pre_state)) {
                        out.push_back(std::move(ev));
                    }
                }
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const BayesCritEvent& a, const BayesCritEvent& b) {
        return a.priority > b.priority;
    });
    if (static_cast<int>(out.size()) > cap_ev) {
        out.resize(static_cast<Sz>(cap_ev));
    }
    return out;
}

void populate_bayes_pre_event_world_state(
    const BayesCritEvent& ev,
    const std::uint8_t* world_4x37,
    int hero_seat,
    const mahcu::Tables& tables,
    mahcu::State& st_out
) noexcept {
    st_out = ev.pre_state;
    const int opp = ev.opp & 3;
    const int rel_z = ((opp - (hero_seat & 3) + 4) & 3) - 1;
    st_out.current_player = static_cast<mahcu::i8>(opp);

    // Zero all furiten/can_win flags so no ground-truth future state can ever leak into opp view.
    for (int p = 0; p < 4; ++p) {
        st_out.players.furiten_by_discard[p] = false;
        st_out.players.furiten_by_pass[p] = false;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            st_out.players.can_win[p][f] = false;
        }
    }

    mahcu::i8 h13[mahcu::kTileTypesWithRed]{};
    if (rel_z >= 0 && rel_z < 3 && world_4x37 != nullptr) {
        const std::uint8_t* wz = world_4x37 + static_cast<Sz>(rel_z) * 37U;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            h13[f] = static_cast<mahcu::i8>(wz[f]);
        }
    }
    // Reconstruct rolled-back opponent waits and furiten strictly from counterfactual world +
    // rolled-back public river & action_history (zero leakage from root_state!).
    bool cw[mahcu::kTileTypes]{};
    mahcu::hand_can_win_all(tables, h13, cw);
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        st_out.players.can_win[opp][f] = cw[f];
    }
    bool fur_disc = false;
    const int opp_dc =
        std::clamp(static_cast<int>(st_out.players.discard_counts[opp]), 0, mahcu::kMaxRiverTiles);
    for (int slot = 0; slot < opp_dc; ++slot) {
        const int rt = mahcu::river_tile(st_out.players.river[opp][slot]);
        if (rt >= 0 && cw[mahcu::to_tile_type(rt)]) {
            fur_disc = true;
            break;
        }
    }
    st_out.players.furiten_by_discard[opp] = fur_disc;

    // Non-Riichi pass-furiten clears on draw/call (rules.hpp:123-125); reconstruct permanent
    // post-Riichi pass-furiten strictly from rolled-back action_history when opp is in Riichi.
    bool fur_pass = false;
    if (st_out.players.riichi[opp]) {
        const int pre_rstep =
            std::clamp(static_cast<int>(st_out.round.round_step), 0, mahcu::kActionHistoryLength);
        int rii_idx = -1;
        for (int hi = 0; hi < pre_rstep; ++hi) {
            if (static_cast<int>(st_out.round.action_history[0][hi]) == opp &&
                static_cast<int>(st_out.round.action_history[1][hi]) == mahcu::kActionRiichi) {
                rii_idx = hi;
                break;
            }
        }
        if (rii_idx >= 0) {
            for (int hi = rii_idx + 2; hi < pre_rstep; ++hi) {
                const int ep = static_cast<int>(st_out.round.action_history[0][hi]);
                const int ea = static_cast<int>(st_out.round.action_history[1][hi]);
                const int etsu = static_cast<int>(st_out.round.action_history[2][hi]);
                if (ep != opp && etsu >= 0 && ea >= 0 && ea < mahcu::kTileTypesWithRed &&
                    cw[mahcu::to_tile_type(ea)]) {
                    fur_pass = true;
                    break;
                }
            }
        }
    }
    st_out.players.furiten_by_pass[opp] = fur_pass;

    // Reconstruct exact pre-discard 14-tile hand = world_hand[k, opp] + discarded_tile.
    mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
    mahcu::copy_hand37(h13, h37);
    const int t37 = ev.tile37;
    if (t37 >= 0 && t37 < mahcu::kTileTypesWithRed) {
        const int face = mahcu::to_tile_type(t37);
        const int rf = (face == 4) ? 34 : ((face == 13) ? 35 : ((face == 22) ? 36 : -1));
        const int cur_face_cnt =
            static_cast<int>(h37[face]) + ((rf >= 0) ? static_cast<int>(h37[rf]) : 0);
        if (cur_face_cnt < 4 && (t37 < 34 || h37[t37] == 0)) {
            h37[t37] = static_cast<mahcu::i8>(h37[t37] + 1);
        }
    }

    mahcu::u8 mask[mahcu::kMaxActions]{};
    const mahcu::RuleConfig rcfg = get_active_agari_rule_config_tls();
    // rollback_public_state_to restores next_deck_ix to opp's post-draw value, so live draws
    // remaining after this draw is (next_deck_ix - last_deck_ix + 1), matching rules.hpp:235.
    const int live_draws_left = std::max(
        0,
        static_cast<int>(st_out.round.next_deck_ix) - static_cast<int>(st_out.round.last_deck_ix) +
            1
    );
    st_out.round.is_haitei = (live_draws_left == 0);
    if (ev.is_tsumogiri && t37 >= 0 && t37 < mahcu::kTileTypesWithRed && h37[t37] > 0) {
        st_out.round.last_draw = static_cast<mahcu::i8>(t37);
        mahcu::mask_after_draw(tables, st_out, h37, opp, t37, rcfg, live_draws_left, mask);
    } else {
        st_out.round.last_draw = -1;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            mask[f] = (h37[f] > 0) ? 1U : 0U;
        }
        const bool cannot_kan = mahcu::kan_limit_reached(st_out);
        if (!st_out.round.is_haitei && !cannot_kan) {
            for (int type = 0; type < mahcu::kTileTypes; ++type) {
                const bool can_kan = mahcu::hand_can_closed_kan(h37, type) ||
                    (st_out.players.pon[opp][type] > 0 && mahcu::hand_can_added_kan(h37, type));
                mask[mahcu::kTileTypesWithRed + type] = can_kan ? 1U : 0U;
            }
        }
        const bool can_riichi = !st_out.players.riichi[opp] &&
            st_out.players.is_hand_concealed[opp] &&
            live_draws_left >= mahcu::kMinLiveDrawsForRiichi &&
            st_out.round.score[opp] >= mahcu::kRiichiBetScore &&
            mahcu::hand_can_riichi(tables, h37);
        mask[mahcu::kActionRiichi] = can_riichi ? 1U : 0U;
    }
    mahcu::set_player_hand(st_out.players, opp, h37);
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st_out.players.legal_action_mask[opp][a] = mask[a];
        st_out.legal_action_mask[a] = mask[a];
    }
}

}  // namespace

void v72_bayes_auto_temper_gpu(
    const float* d_log_lik,
    int k_pool,
    float ess_floor_ratio,
    float* d_weights_out,
    float* d_meta2_out,
    cudaStream_t stream
) {
    v72_r34_bayes_temper_kernel<<<1U, 32U, 0U, stream>>>(
        {d_log_lik, d_weights_out, d_meta2_out, k_pool, ess_floor_ratio}
    );
}

void v72_r4_compact_desc_run(const V72R4CompactDescParams& p, cudaStream_t stream) {
    if (p.lanes <= 0) {
        return;
    }
    v72_r4_compact_desc_kernel<<<static_cast<unsigned int>((p.lanes + 3) / 4), 128U, 0U, stream>>>(
        {p.dense_desc,
         p.ev_lens,
         p.latch_done,
         p.roll_done,
         p.compact_desc,
         p.offsets_out,
         p.lc_out,
         p.d_tc2,
         p.lanes,
         p.cap_cands}
    );
}

float v72_tenhou_rank_util(int rank, float uma_lambda) noexcept {
    return rank_util_hd(rank, uma_lambda);
}

float v72_rank_util(int rank, V72UtilityMode mode, float uma_lambda) noexcept {
    return rank_util_payoff(rank, v72_payoff_vec(mode, uma_lambda));
}

void v72_exact_uradora_hit_dist(
    const int unseen_face34[34],
    const int hero_hand_face34[34],
    int num_ura_slots,
    double out_probs[21]
) noexcept {
    for (int h = 0; h < 21; ++h) {
        out_probs[h] = 0.0;
    }
    const int d = std::clamp(num_ura_slots, 0, 5);
    int total_m = 0;
    for (int f = 0; f < 34; ++f) {
        total_m += std::max(0, unseen_face34[f]);
    }
    if (d <= 0 || total_m < d) {
        out_probs[0] = 1.0;
        return;
    }
    // Exact O(34 * d * 4d) subset-counting DP over 34 indicator faces without replacement.
    // dp[t][h] = sum of product_{f} binom(unseen[f], k_f) over subsets of size t giving h ura hits.
    static constexpr double kBinom[5][5] = {
        {1.0, 0.0, 0.0, 0.0, 0.0},
        {1.0, 1.0, 0.0, 0.0, 0.0},
        {1.0, 2.0, 1.0, 0.0, 0.0},
        {1.0, 3.0, 3.0, 1.0, 0.0},
        {1.0, 4.0, 6.0, 4.0, 1.0},
    };
    double dp[6][21]{};
    dp[0][0] = 1.0;
    int max_t = 0;
    int max_h = 0;
    for (int f = 0; f < 34; ++f) {
        const int u = std::clamp(unseen_face34[f], 0, 4);
        if (u <= 0) {
            continue;
        }
        const int dora_f = mahcu::dora_of_indicator(f);
        const int c = std::clamp(hero_hand_face34[dora_f], 0, 4);
        const int next_max_t = std::min(d, max_t + u);
        const int next_max_h = std::min(20, max_h + std::min(u, d) * c);
        for (int t = max_t; t >= 0; --t) {
            const int lim_k = std::min(u, d - t);
            for (int h = max_h; h >= 0; --h) {
                const double base = dp[t][h];
                if (base == 0.0) {
                    continue;
                }
                for (int k = 1; k <= lim_k; ++k) {
                    const int nh = std::min(20, h + k * c);
                    dp[t + k][nh] += base * kBinom[u][k];
                }
            }
        }
        max_t = next_max_t;
        max_h = next_max_h;
    }
    double tot_ways = 0.0;
    for (int h = 0; h < 21; ++h) {
        tot_ways += dp[d][h];
    }
    if (tot_ways <= 0.0) {
        out_probs[0] = 1.0;
        return;
    }
    const double inv = 1.0 / tot_ways;
    for (int h = 0; h < 21; ++h) {
        out_probs[h] = dp[d][h] * inv;
    }
}

double v72_maurer_pontil_eb_lower(
    const double* diffs,
    int n,
    double range_r,
    double delta
) noexcept {
    if (diffs == nullptr || n < 2 || range_r <= 0.0) {
        return -1.0e9;
    }
    const double nd = static_cast<double>(n);
    double mean = 0.0;
    for (int i = 0; i < n; ++i) {
        mean += diffs[i];
    }
    mean /= nd;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = diffs[i] - mean;
        ss += d * d;
    }
    const double v_hat = ss / (nd - 1.0);
    const double log_term = std::log(2.0 / std::clamp(delta, 1.0e-9, 0.5));
    const double rad =
        std::sqrt(2.0 * v_hat * log_term / nd) + (7.0 * range_r * log_term) / (3.0 * (nd - 1.0));
    return mean - rad;
}

double v72_stratified_residual_mean(
    const double* c_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g,
    int n_sampled
) noexcept {
    if (c_all == nullptr || n_total <= 0) {
        return 0.0;
    }
    double mean_c = 0.0;
    for (int i = 0; i < n_total; ++i) {
        mean_c += c_all[i];
    }
    mean_c /= static_cast<double>(n_total);
    if (stratum_of == nullptr || sampled_idx == nullptr || sampled_g == nullptr || n_sampled <= 0 ||
        num_strata <= 0) {
        return mean_c;
    }
    std::vector<int> nh(static_cast<Sz>(num_strata), 0);
    std::vector<int> mh(static_cast<Sz>(num_strata), 0);
    std::vector<double> sum_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata) {
            ++nh[static_cast<Sz>(h)];
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata) {
            ++mh[static_cast<Sz>(h)];
            sum_res[static_cast<Sz>(h)] += (sampled_g[j] - c_all[idx]);
        }
    }
    double corr = 0.0;
    for (int h = 0; h < num_strata; ++h) {
        const Sz hu = static_cast<Sz>(h);
        if (nh[hu] > 0 && mh[hu] > 0) {
            corr += (static_cast<double>(nh[hu]) / static_cast<double>(n_total)) *
                (sum_res[hu] / static_cast<double>(mh[hu]));
        }
    }
    return mean_c + corr;
}

double v72_stratified_paired_se(
    const double* c_diff_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g_diff,
    int n_sampled
) noexcept {
    if (c_diff_all == nullptr || stratum_of == nullptr || sampled_idx == nullptr ||
        sampled_g_diff == nullptr || n_total <= 1 || n_sampled <= 1 || num_strata <= 0) {
        return 0.0;
    }
    std::vector<int> nh(static_cast<Sz>(num_strata), 0);
    std::vector<int> mh(static_cast<Sz>(num_strata), 0);
    std::vector<double> sum_c_pop(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> sum_g(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> sum_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata) {
            ++nh[static_cast<Sz>(h)];
            sum_c_pop[static_cast<Sz>(h)] += c_diff_all[i];
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata) {
            ++mh[static_cast<Sz>(h)];
            sum_g[static_cast<Sz>(h)] += sampled_g_diff[j];
            sum_res[static_cast<Sz>(h)] += (sampled_g_diff[j] - c_diff_all[idx]);
        }
    }
    std::vector<double> ss_c_pop(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> ss_g(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> ss_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata && nh[static_cast<Sz>(h)] > 0) {
            const double d = c_diff_all[i] -
                sum_c_pop[static_cast<Sz>(h)] / static_cast<double>(nh[static_cast<Sz>(h)]);
            ss_c_pop[static_cast<Sz>(h)] += d * d;
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata && mh[static_cast<Sz>(h)] > 0) {
            const Sz hu = static_cast<Sz>(h);
            const double dg = sampled_g_diff[j] - sum_g[hu] / static_cast<double>(mh[hu]);
            const double dr =
                (sampled_g_diff[j] - c_diff_all[idx]) - sum_res[hu] / static_cast<double>(mh[hu]);
            ss_g[hu] += dg * dg;
            ss_res[hu] += dr * dr;
        }
    }
    double var_tot = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n_total);
    for (int h = 0; h < num_strata; ++h) {
        const Sz hu = static_cast<Sz>(h);
        if (nh[hu] <= 0) {
            continue;
        }
        const double wh = static_cast<double>(nh[hu]) * inv_n;
        const double nh_d = static_cast<double>(nh[hu]);
        const double mh_d = static_cast<double>(mh[hu]);
        const double s2_c_pop =
            (nh[hu] >= 2) ? (ss_c_pop[hu] / static_cast<double>(nh[hu] - 1)) : 0.0;
        if (mh[hu] >= 2) {
            const double s2_g = ss_g[hu] / static_cast<double>(mh[hu] - 1);
            const double s2_res = ss_res[hu] / static_cast<double>(mh[hu] - 1);
            const double fpc = std::max(0.0, 1.0 - mh_d / nh_d);
            // Exact Law of Total Variance: superpopulation variance of K worlds + finite-stratum
            // subsampling residual variance (collapses cleanly to s2_g/nh at mh==nh and to
            // standard Neyman s2_g/mh when c==0!).
            var_tot += wh * wh * (s2_g / nh_d + fpc * s2_res / mh_d);
        } else {
            var_tot += wh * wh * (s2_c_pop / nh_d);
        }
    }
    return std::sqrt(std::max(0.0, var_tot));
}

void v72_extract_public_search_state(
    const mahcu::State& st,
    const mahcu::Tables& host_tables,
    V72OorasuState& oo,
    float row_sums_4_out[4],
    float col_sums_37_out[37]
) {
    oo = {};
    const int hero = static_cast<int>(st.current_player) & 3;
    oo.hero_seat = static_cast<std::uint8_t>(hero);
    oo.dealer = static_cast<std::uint8_t>(st.round.dealer & 3);
    oo.round_num = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.round)));
    oo.kyotaku = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.kyotaku)));
    oo.honba = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.honba)));
    const int live_w = std::clamp(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );
    oo.live_wall = static_cast<std::uint8_t>(live_w);
    for (int p = 0; p < 4; ++p) {
        oo.scores[p] = st.round.score[p] * 100;
        oo.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
    }
    oo.can_ron = (st.legal_action_mask[mahcu::kActionRon] != 0U) ? 1U : 0U;
    oo.can_tsumo = (st.legal_action_mask[mahcu::kActionTsumo] != 0U) ? 1U : 0U;
    // Public omote dora counts ONLY (never reads hidden ura_dora_indicators!).
    mahcu::i8 omote_dora[mahcu::kTileTypes]{};
    int n_dora_ind = 0;
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        const int ind = static_cast<int>(st.round.dora_indicators[d]);
        if (ind >= 0 && ind < mahcu::kTileTypesWithRed) {
            omote_dora[mahcu::dora_of_indicator(mahcu::to_tile_type(ind))] += 1;
            ++n_dora_ind;
        }
    }
    const mahcu::RuleConfig active_rules = get_active_agari_rule_config_tls();
    const bool hero_riichi = (st.players.riichi[hero] != 0);
    oo.hero_riichi = hero_riichi ? 1U : 0U;
    oo.num_ura_slots = active_rules.enable_ura_dora
        ? static_cast<std::uint8_t>(std::clamp(n_dora_ind, 0, 5))
        : static_cast<std::uint8_t>(0U);
    oo.ura_hit_probs[0] = 1.0F;
    const bool hero_ippatsu =
        active_rules.enable_ippatsu && (st.players.ippatsu[hero] != 0) && hero_riichi;
    const bool hero_dbl_riichi = (st.players.double_riichi[hero] != 0);
    int ron_base_fan = 0;
    int ron_base_fu = 30;
    bool ron_is_ym = false;
    int tsumo_base_fan = 0;
    int tsumo_base_fu = 30;
    bool tsumo_is_ym = false;
    if (oo.can_ron != 0U && st.round.last_player >= 0 && st.round.last_player < 4) {
        oo.ron_target_seat = static_cast<std::uint8_t>(st.round.last_player);
        const bool robbing = (st.round.kan_declared != 0);
        const bool houtei = (st.round.is_haitei != 0) && !robbing;
        const int sit_han = (hero_ippatsu ? 1 : 0) + (hero_dbl_riichi ? 1 : 0) + (robbing ? 1 : 0) +
            (houtei ? 1 : 0);
        if (host_tables.yaku != nullptr && st.round.target >= 0 &&
            st.round.target < mahcu::kTileTypesWithRed) {
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                host_tables,
                st.players.hand_with_red[hero],
                st.players.melds[hero],
                st.players.meld_counts[hero],
                st.round.target,
                hero_riichi,
                true,
                st.round.round / mahcu::kPlayers,
                st.round.seat_wind[hero],
                omote_dora,
                active_rules.use_red_fives,
                nullptr,
                active_rules.enable_single_double_yakuman
            );
            const bool is_ym = yv.has_yaku && (yv.fu == 0);
            if (is_ym || yv.has_yaku || sit_han > 0) {
                const int fan = is_ym ? std::max(1, static_cast<int>(yv.fan))
                                      : std::max(1, static_cast<int>(yv.fan) + sit_han);
                const int fu = is_ym ? 0 : std::max(20, static_cast<int>(yv.fu));
                ron_base_fan = fan;
                ron_base_fu = fu;
                ron_is_ym = is_ym;
                const int bp = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
                oo.ron_pts = ceil100_hd(bp * ((hero == static_cast<int>(oo.dealer)) ? 6 : 4));
            }
        } else {
            const int fan = std::max(1, 1 + sit_han);
            ron_base_fan = fan;
            ron_base_fu = 30;
            const int bp = mahcu::yaku_score(fan, 30, active_rules.enable_kiriage_mangan);
            oo.ron_pts = ceil100_hd(bp * ((hero == static_cast<int>(oo.dealer)) ? 6 : 4));
        }
    }
    if (oo.can_tsumo != 0U) {
        const bool after_kan = (st.round.can_after_kan != 0);
        const bool is_haitei = (st.round.is_haitei != 0) && !after_kan;
        const bool pure_first = mahcu::is_uninterrupted_first_turn(st, st.round.next_deck_ix);
        const int sit_han = (after_kan ? 1 : 0) + (hero_ippatsu ? 1 : 0) +
            (hero_dbl_riichi ? 1 : 0) + (is_haitei ? 1 : 0);
        if (host_tables.yaku != nullptr && st.round.last_draw >= 0 &&
            st.round.last_draw < mahcu::kTileTypesWithRed) {
            mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
            for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
                h37[t] = st.players.hand_with_red[hero][t];
            }
            if (h37[st.round.last_draw] > 0) {
                --h37[st.round.last_draw];
            }
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                host_tables,
                h37,
                st.players.melds[hero],
                st.players.meld_counts[hero],
                st.round.last_draw,
                hero_riichi,
                false,
                st.round.round / mahcu::kPlayers,
                st.round.seat_wind[hero],
                omote_dora,
                active_rules.use_red_fives,
                nullptr,
                active_rules.enable_single_double_yakuman
            );
            const bool hand_ym = yv.has_yaku && (yv.fu == 0);
            const bool is_ym = hand_ym || pure_first;
            if (is_ym || yv.has_yaku || sit_han > 0) {
                int fan = static_cast<int>(yv.fan);
                if (hand_ym) {
                    fan = std::max(1, fan + (pure_first ? 1 : 0));
                } else if (pure_first) {
                    fan = 1;
                } else {
                    fan = std::max(1, fan + sit_han);
                }
                const int fu = is_ym ? 0 : std::max(20, static_cast<int>(yv.fu));
                tsumo_base_fan = fan;
                tsumo_base_fu = fu;
                tsumo_is_ym = is_ym;
                oo.tsumo_basic_pts = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
            }
        } else {
            const int fan = pure_first ? 1 : std::max(1, 1 + sit_han);
            const int fu = pure_first ? 0 : 30;
            tsumo_base_fan = fan;
            tsumo_base_fu = fu;
            tsumo_is_ym = pure_first;
            oo.tsumo_basic_pts = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
        }
    }

    // Hero discard tenpai check (purely from hero's own hand_with_red[37], never hand[34]!).
    // Using hand_can_win_all prevents false tenpai on 4-in-hand sole waits (empty tenpai).
    mahcu::i32 h34[34]{};
    int htot = 0;
    for (int f = 0; f < 34; ++f) {
        h34[f] = static_cast<mahcu::i32>(st.players.hand[hero][f]);
        htot += h34[f];
    }
    const bool has_can_win_tbl =
        (host_tables.hand_bits != nullptr && host_tables.suit_flags != nullptr);
    auto hand37_has_wait = [&](const mahcu::i8 h37_in[mahcu::kTileTypesWithRed]) -> bool {
        bool cw[mahcu::kTileTypes]{};
        mahcu::hand_can_win_all(host_tables, h37_in, cw);
        for (int w = 0; w < mahcu::kTileTypes; ++w) {
            if (cw[w]) {
                return true;
            }
        }
        return false;
    };
    if (has_can_win_tbl) {
        if (htot % 3 == 2) {
            mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
            mahcu::copy_hand37(st.players.hand_with_red[hero], h37);
            for (int f = 0; f < 34; ++f) {
                if (h34[f] > 0) {
                    const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
                    const int rem_slot = (h37[f] > 0) ? f : rf;
                    if (rem_slot >= 0 && h37[rem_slot] > 0) {
                        --h37[rem_slot];
                        oo.disc_keeps_tenpai[f] = hand37_has_wait(h37) ? 1U : 0U;
                        ++h37[rem_slot];
                    }
                }
            }
        } else {
            oo.is_currently_tenpai = hand37_has_wait(st.players.hand_with_red[hero]) ? 1U : 0U;
        }
    } else if (host_tables.shanten != nullptr) {
        if (htot % 3 == 2) {
            for (int f = 0; f < 34; ++f) {
                if (h34[f] > 0) {
                    --h34[f];
                    oo.disc_keeps_tenpai[f] =
                        (mahcu::shanten_number(host_tables, h34) == 0) ? 1U : 0U;
                    ++h34[f];
                }
            }
        } else {
            oo.is_currently_tenpai = (mahcu::shanten_number(host_tables, h34) == 0) ? 1U : 0U;
        }
    }

    // Exact public-only unseen tile counts across all 37 faces (0..33 black + 34..36 red5)
    int vis37[37]{};
    // 1. Hero's own hand
    for (int f = 0; f < 37; ++f) {
        vis37[f] += static_cast<int>(st.players.hand_with_red[hero][f]);
    }
    // 2. All 4 rivers (excluding called-away tiles, matching mahcu::observation) + all 4 melds
    for (int p = 0; p < 4; ++p) {
        const int rc = static_cast<int>(st.players.discard_counts[p]);
        for (int i = 0; i < rc && i < mahcu::kMaxRiverTiles; ++i) {
            const mahcu::u16 rv = st.players.river[p][i];
            if (mahcu::river_is_called_away(rv)) {
                continue;
            }
            const int t = mahcu::river_tile(rv);
            if (t >= 0 && t < 37) {
                ++vis37[t];
            }
        }
        const int mc = static_cast<int>(st.players.meld_counts[p]);
        for (int m = 0; m < mc && m < mahcu::kMaxMelds; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int target = mahcu::meld_target_type(mw);
            const bool has_red = mahcu::meld_contains_red(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int low =
                    std::clamp(target - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    int tf = low + k;
                    if (has_red && (tf == 4 || tf == 13 || tf == 22)) {
                        tf = 34 + tf / 9;
                    }
                    if (tf >= 0 && tf < 37) {
                        ++vis37[tf];
                    }
                }
            } else {
                const int nm = mahcu::meld_is_kan(mw) ? 4 : 3;
                const bool five_red = has_red && (target == 4 || target == 13 || target == 22);
                const int blk_n = five_red ? (nm - 1) : nm;
                if (target >= 0 && target < 34) {
                    vis37[target] += blk_n;
                    if (five_red) {
                        ++vis37[34 + target / 9];
                    }
                }
            }
        }
    }
    // 3. Visible dora indicators (unrevealed slots stay -1)
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        const int di_t = static_cast<int>(st.round.dora_indicators[d]);
        if (di_t >= 0 && di_t < 37) {
            ++vis37[di_t];
        }
    }

    int sum_col = 0;
    for (int f = 0; f < 37; ++f) {
        const int cap = (f >= 34) ? 1 : ((f == 4 || f == 13 || f == 22) ? 3 : 4);
        const int rem = std::clamp(cap - vis37[f], 0, cap);
        col_sums_37_out[f] = static_cast<float>(rem);
        sum_col += rem;
    }
    int opp_sum = 0;
    for (int r = 0; r < 3; ++r) {
        const int opp = (hero + 1 + r) & 3;
        const int hsz = std::max(1, 13 - 3 * static_cast<int>(st.players.meld_counts[opp]));
        row_sums_4_out[r] = static_cast<float>(hsz);
        opp_sum += hsz;
    }
    // Exact residual unseen wall + unseen dead wall slots guarantees sum(row_sums) == sum(col_sums)!
    row_sums_4_out[3] = static_cast<float>(std::max(0, sum_col - opp_sum));

    // Exact 32-bit reachable-ura bitmask DP, AgariOrder.CERTIFIED, and generating-function DP
    // whenever hero can win (purely public unseen pool + hero's own hand & melds — zero leakage!).
    oo.reachable_ura_mask = 1U;
    oo.ron_cert = 0U;
    oo.tsumo_cert = 0U;
    if (oo.can_ron != 0U || oo.can_tsumo != 0U) {
        int unseen34[34]{};
        for (int f = 0; f < 34; ++f) {
            unseen34[f] = static_cast<int>(col_sums_37_out[f] + 0.5F);
        }
        unseen34[4] += static_cast<int>(col_sums_37_out[34] + 0.5F);
        unseen34[13] += static_cast<int>(col_sums_37_out[35] + 0.5F);
        unseen34[22] += static_cast<int>(col_sums_37_out[36] + 0.5F);

        int hero_full34[34]{};
        for (int f = 0; f < 34; ++f) {
            hero_full34[f] = static_cast<int>(st.players.hand[hero][f]);
        }
        if (oo.can_ron != 0U && st.round.target >= 0 &&
            st.round.target < mahcu::kTileTypesWithRed) {
            ++hero_full34[mahcu::to_tile_type(st.round.target)];
        }
        // Include all hero melds (Chi/Pon/Kan) for exact dora-copy accounting.
        const int hmc = static_cast<int>(st.players.meld_counts[hero]);
        for (int m = 0; m < hmc && m < mahcu::kMaxMelds; ++m) {
            const mahcu::u16 mw = st.players.melds[hero][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int tf = mahcu::meld_target_type(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int low = std::clamp(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    if (low + k >= 0 && low + k < 34) {
                        hero_full34[low + k] = std::min(4, hero_full34[low + k] + 1);
                    }
                }
            } else if (tf >= 0 && tf < 34) {
                const int nm = mahcu::meld_is_kan(mw) ? 4 : 3;
                hero_full34[tf] = std::min(4, hero_full34[tf] + nm);
            }
        }

        oo.reachable_ura_mask = agari_reachable_ura_mask(
            unseen34,
            hero_full34,
            hero_riichi,
            static_cast<int>(oo.num_ura_slots)
        );

        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            active_rules,
            std::max(0, static_cast<int>(st.round.round_limit))
        );
        // Active pao (sekinin-barai) alters score transfers and can trigger Tobi or shift rank;
        // never issue CertTop/CertBottom when mahcu::pao_info indicates liability.
        const bool hero_pao_active =
            active_rules.enable_pao && mahcu::pao_info(st, hero, active_rules).active;
        if (oo.can_ron != 0U && ron_base_fan > 0 && oo.ron_target_seat < 4U) {
            AgariCertInput ci{};
            for (int p = 0; p < 4; ++p) {
                ci.scores[p] = oo.scores[p];
                ci.init_wind[p] = oo.init_wind[p];
            }
            ci.hero_seat = hero;
            ci.dealer = static_cast<int>(oo.dealer);
            ci.round_num = static_cast<int>(oo.round_num);
            ci.honba = static_cast<int>(oo.honba);
            ci.kyotaku = static_cast<int>(oo.kyotaku);
            ci.live_wall = static_cast<int>(oo.live_wall);
            ci.is_tsumo = false;
            ci.ron_target_seat = static_cast<int>(oo.ron_target_seat);
            ci.base_han = ron_base_fan;
            ci.base_fu = ron_base_fu;
            ci.is_yakuman = ron_is_ym;
            ci.reachable_ura_mask = oo.reachable_ura_mask;
            ci.pao_active = hero_pao_active;
            oo.ron_cert = static_cast<std::uint8_t>(agari_certify_win(ci, cert_rules));
        }
        if (oo.can_tsumo != 0U && tsumo_base_fan > 0) {
            AgariCertInput ci{};
            for (int p = 0; p < 4; ++p) {
                ci.scores[p] = oo.scores[p];
                ci.init_wind[p] = oo.init_wind[p];
            }
            ci.hero_seat = hero;
            ci.dealer = static_cast<int>(oo.dealer);
            ci.round_num = static_cast<int>(oo.round_num);
            ci.honba = static_cast<int>(oo.honba);
            ci.kyotaku = static_cast<int>(oo.kyotaku);
            ci.live_wall = static_cast<int>(oo.live_wall);
            ci.is_tsumo = true;
            ci.ron_target_seat = -1;
            ci.base_han = tsumo_base_fan;
            ci.base_fu = tsumo_base_fu;
            ci.is_yakuman = tsumo_is_ym;
            ci.reachable_ura_mask = oo.reachable_ura_mask;
            ci.pao_active = hero_pao_active;
            oo.tsumo_cert = static_cast<std::uint8_t>(agari_certify_win(ci, cert_rules));
        }

        if (hero_riichi && oo.num_ura_slots > 0U) {
            double probs21[21]{};
            v72_exact_uradora_hit_dist(
                unseen34,
                hero_full34,
                static_cast<int>(oo.num_ura_slots),
                probs21
            );
            for (int k = 0; k < 8; ++k) {
                oo.ura_hit_probs[k] = static_cast<float>(probs21[k]);
            }
            double tail = 0.0;
            for (int k = 8; k < 21; ++k) {
                tail += probs21[k];
            }
            oo.ura_hit_probs[8] = static_cast<float>(tail);
            const int ron_mult = (hero == static_cast<int>(oo.dealer)) ? 6 : 4;
            for (int k = 0; k < 9; ++k) {
                if (ron_base_fan > 0) {
                    const int bp = ron_is_ym
                        ? mahcu::yaku_score(ron_base_fan, 0, active_rules.enable_kiriage_mangan)
                        : mahcu::yaku_score(
                              ron_base_fan + k,
                              ron_base_fu,
                              active_rules.enable_kiriage_mangan
                          );
                    oo.ron_pts_by_ura[k] = ceil100_hd(bp * ron_mult);
                }
                if (tsumo_base_fan > 0) {
                    oo.tsumo_bp_by_ura[k] = tsumo_is_ym
                        ? mahcu::yaku_score(tsumo_base_fan, 0, active_rules.enable_kiriage_mangan)
                        : mahcu::yaku_score(
                              tsumo_base_fan + k,
                              tsumo_base_fu,
                              active_rules.enable_kiriage_mangan
                          );
                }
            }
        }
    }
}

void V72SearchR34Engine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const V72ModelConfig& fast_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds,
    int max_rollout_lanes
) {
    free_all();
    max_worlds_ = std::max(1, max_worlds);
    max_roll_lanes_ = std::max(1, max_rollout_lanes);
    host_tables_view_ = host_tables.view;
    fast_cfg_ = fast_cfg;
    privq_cfg_ = privq_cfg;

    base_.init(actor_cfg, privq_cfg, bnet_cfg, host_tables, max_worlds_);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    batch_root1_ = std::make_unique<mahcu::CudaBatch>(host_tables.view, ecfg, 1, 72701ULL, false);
    batch_worlds_ =
        std::make_unique<mahcu::CudaBatch>(host_tables.view, ecfg, max_worlds_, 72702ULL, false);
    mahcu::EngineConfig ecfg_roll = ecfg;
    ecfg_roll.crn_round_wall_key = true;
    ecfg_roll.per_seat_draw_queues = true;
    batch_roll_ = std::make_unique<mahcu::CudaBatch>(
        host_tables.view,
        ecfg_roll,
        max_roll_lanes_,
        72703ULL,
        false
    );

    ws_fast_.allocate(fast_cfg_, max_roll_lanes_, max_roll_lanes_ * mahcu::kMaxActions, true);
    ws_leaf_q_.allocate(privq_cfg_, max_roll_lanes_, max_roll_lanes_ * mahcu::kMaxActions, true);

    const Sz K = static_cast<Sz>(max_worlds_);
    const Sz L = static_cast<Sz>(max_roll_lanes_);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "r34 mal");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "r34 memset");
    };
    mal(d_root_tok71_, 39U * 64U);
    mal(d_root_tok72_, static_cast<Sz>(kV72PublicWireFloats));
    mal(d_root_desc_d_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_root_desc_c_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_root_ev_, 72U);
    mal(d_root_evl_, 1U);
    mal(d_root_rows4_, 4U);
    mal(d_root_cols37_, 37U);
    mal(d_root_forbid_, 148U);
    mal(d_root_eq_logits_, static_cast<Sz>(kMaxAct));

    mal(d_opp_hands_, K * 102U);
    mal(d_opp_aka_, K * 9U);
    mal(d_wall_bag_, K * 34U);
    mal(d_wall_aka_, K * 3U);
    mal(d_world_seeds_, K);
    mal(d_world_perm_, K);
    ck(cudaMallocHost(&h_world_valid_pin_, K * sizeof(std::uint8_t)), "r34 pin wvalid");
    mal(d_dealin34_, 1U);
    mal(d_oorasu_, 1U);
    mal(d_r3_q_in_, static_cast<Sz>(kMaxAct));
    mal(d_r3_actor_in_, static_cast<Sz>(kMaxAct));
    mal(d_r3_desc_in_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_r3_q_out_, static_cast<Sz>(kMaxAct));
    mal(d_r3_sigma_out_, static_cast<Sz>(kMaxAct));
    mal(d_r3_meta_out_, 4U);

    mal(d_roll_tok71_, L * 39U * 64U);
    mal(d_roll_tok72_, L * static_cast<Sz>(kV72PublicWireFloats));
    mal(d_roll_priv_, L * static_cast<Sz>(kV72PrivWireFloats));
    mal(d_roll_desc_d_, L * static_cast<Sz>(kMaxAct) * 16U);
    mal(d_roll_desc_c_, L * static_cast<Sz>(mahcu::kMaxActions) * 16U);
    mal(d_roll_offs_, L);
    mal(d_roll_lc_, L);
    mal(d_roll_tc2_, 2U);
    mal(d_roll_ev_, L * 72U);
    mal(d_roll_evl_, L);
    mal(d_roll_acts_, L);
    mal(d_cand_mahcu_, 16U);
    mal(d_roll_meta_, L);
    mal(d_latched_priv_, L * static_cast<Sz>(kV72PrivWireFloats));
    mal(d_latched_meta_, L);
    mal(d_latched_ev_, L * 72U);
    mal(d_latched_evl_, L);
    mal(d_lane_latched_, L);
    mal(d_roll_done_, L);
    mal(d_roll_world_orig_, K);
    mal(d_latch_cnt_, 2U);
    mal(d_leaf_util_, L);
    mal(d_bayes_ll_, K);
    mal(d_bayes_w_, K);
    mal(d_bayes_meta2_, 2U);
    mal(d_bayes_tgt_act_, L);
    mal(d_bayes_world_idx_, L);
    ck(cudaMallocHost(&h_tc2_pin_, 2U * sizeof(U32)), "r34 pin tc2");
    ck(cudaMallocHost(&h_latch_cnt_pin_, 2U * sizeof(U32)), "r34 pin lcnt");
    ck(cudaMallocHost(&h_leaf_util_pin_, L * sizeof(float)), "r34 pin leaf");
    ck(cudaMallocHost(&h_q_kxa_pin_, K * static_cast<Sz>(kMaxAct) * sizeof(float)), "r34 pin qkxa");
    ck(cudaMallocHost(&h_bayes_w_pin_, K * sizeof(float)), "r34 pin bw");
    ck(cudaMallocHost(&h_bayes_meta2_pin_, 2U * sizeof(float)), "r34 pin bm2");
    ck(cudaMallocHost(&h_worlds_pin_, K * 148U * sizeof(std::uint8_t)), "r34 pin worlds");
    ck(cudaMallocHost(&h_stage_pin_, 16384U), "r34 pin stage");
}

void V72SearchR34Engine::free_all() noexcept {
    base_.free_all();
    ws_fast_.free_all();
    ws_leaf_q_.free_all();
    batch_root1_.reset();
    batch_worlds_.reset();
    batch_roll_.reset();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(d_root_tok71_);
    fr(d_root_tok72_);
    fr(d_root_desc_d_);
    fr(d_root_desc_c_);
    fr(d_root_ev_);
    fr(d_root_evl_);
    fr(d_root_rows4_);
    fr(d_root_cols37_);
    fr(d_root_forbid_);
    fr(d_root_eq_logits_);
    fr(d_opp_hands_);
    fr(d_opp_aka_);
    fr(d_wall_bag_);
    fr(d_wall_aka_);
    fr(d_world_seeds_);
    fr(d_world_perm_);
    fr(d_dealin34_);
    fr(d_oorasu_);
    fr(d_r3_q_in_);
    fr(d_r3_actor_in_);
    fr(d_r3_desc_in_);
    fr(d_r3_q_out_);
    fr(d_r3_sigma_out_);
    fr(d_r3_meta_out_);
    fr(d_roll_tok71_);
    fr(d_roll_tok72_);
    fr(d_roll_priv_);
    fr(d_roll_desc_d_);
    fr(d_roll_desc_c_);
    fr(d_roll_offs_);
    fr(d_roll_lc_);
    fr(d_roll_tc2_);
    fr(d_roll_ev_);
    fr(d_roll_evl_);
    fr(d_roll_acts_);
    fr(d_cand_mahcu_);
    fr(d_roll_meta_);
    fr(d_latched_priv_);
    fr(d_latched_meta_);
    fr(d_latched_ev_);
    fr(d_latched_evl_);
    fr(d_lane_latched_);
    fr(d_roll_done_);
    fr(d_roll_world_orig_);
    fr(d_latch_cnt_);
    fr(d_leaf_util_);
    fr(d_bayes_ll_);
    fr(d_bayes_w_);
    fr(d_bayes_meta2_);
    fr(d_bayes_tgt_act_);
    fr(d_bayes_world_idx_);
    if (h_world_valid_pin_ != nullptr) {
        (void)cudaFreeHost(h_world_valid_pin_);
        h_world_valid_pin_ = nullptr;
    }
    if (h_tc2_pin_ != nullptr) {
        (void)cudaFreeHost(h_tc2_pin_);
        h_tc2_pin_ = nullptr;
    }
    if (h_latch_cnt_pin_ != nullptr) {
        (void)cudaFreeHost(h_latch_cnt_pin_);
        h_latch_cnt_pin_ = nullptr;
    }
    if (h_leaf_util_pin_ != nullptr) {
        (void)cudaFreeHost(h_leaf_util_pin_);
        h_leaf_util_pin_ = nullptr;
    }
    if (h_q_kxa_pin_ != nullptr) {
        (void)cudaFreeHost(h_q_kxa_pin_);
        h_q_kxa_pin_ = nullptr;
    }
    if (h_bayes_w_pin_ != nullptr) {
        (void)cudaFreeHost(h_bayes_w_pin_);
        h_bayes_w_pin_ = nullptr;
    }
    if (h_bayes_meta2_pin_ != nullptr) {
        (void)cudaFreeHost(h_bayes_meta2_pin_);
        h_bayes_meta2_pin_ = nullptr;
    }
    if (h_worlds_pin_ != nullptr) {
        (void)cudaFreeHost(h_worlds_pin_);
        h_worlds_pin_ = nullptr;
    }
    if (h_stage_pin_ != nullptr) {
        (void)cudaFreeHost(h_stage_pin_);
        h_stage_pin_ = nullptr;
    }
    max_worlds_ = 0;
    max_roll_lanes_ = 0;
}

V72SearchR34Result V72SearchR34Engine::eval_rung3_oorasu_direct(
    const V72OorasuState& oorasu,
    const mahcu::DealInTable34& dealin34,
    const float* h_q_base,
    const float* h_actor_logits,
    const std::int8_t* h_desc_i8,
    int num_actions,
    const V72SearchR34Config& cfg,
    cudaStream_t stream
) {
    const int A = std::clamp(num_actions, 1, kMaxAct);
    ck(cudaMemcpyAsync(d_oorasu_, &oorasu, sizeof(V72OorasuState), cudaMemcpyHostToDevice, stream),
       "r3 oo h2d");
    ck(cudaMemcpyAsync(
           d_dealin34_,
           &dealin34,
           sizeof(mahcu::DealInTable34),
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 di h2d");
    ck(cudaMemcpyAsync(
           d_r3_q_in_,
           h_q_base,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 q h2d");
    ck(cudaMemcpyAsync(
           d_r3_actor_in_,
           h_actor_logits,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 a h2d");
    ck(cudaMemcpyAsync(
           d_r3_desc_in_,
           h_desc_i8,
           static_cast<Sz>(A) * 16U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 d h2d");

    const float* d_eq_ptr = nullptr;
    if (cfg.beta > 0.0F && cfg.eq_logits_host_opt != nullptr) {
        ck(cudaMemcpyAsync(
               d_root_eq_logits_,
               cfg.eq_logits_host_opt,
               static_cast<Sz>(A) * 4U,
               cudaMemcpyHostToDevice,
               stream
           ),
           "r3 eq h2d");
        d_eq_ptr = d_root_eq_logits_;
    }

    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);
    v72_r3_apply_dealin_and_oorasu_kernel<<<1U, 128U, 0U, stream>>>(
        {d_oorasu_,
         d_dealin34_,
         d_r3_q_in_,
         d_r3_actor_in_,
         d_eq_ptr,
         d_r3_desc_in_,
         d_r3_q_out_,
         d_r3_sigma_out_,
         d_r3_meta_out_,
         payoff_vec,
         A,
         cfg.dealin_blend,
         cfg.tau,
         cfg.beta,
         cfg.oorasu_tau,
         cfg.enable_agari_certified}
    );

    V72SearchR34Result out{};
    out.base.num_actions = A;
    out.dealin34 = dealin34;
    float meta4[4]{};
    ck(cudaMemcpyAsync(
           out.q_r3,
           d_r3_q_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r3 q d2h");
    ck(cudaMemcpyAsync(
           out.base.sigma_star,
           d_r3_sigma_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r3 s d2h");
    ck(cudaMemcpyAsync(meta4, d_r3_meta_out_, 16U, cudaMemcpyDeviceToHost, stream), "r3 m d2h");
    ck(cudaStreamSynchronize(stream), "r3 sync");
    for (int i = 0; i < A; ++i) {
        out.base.q_bar[i] = out.q_r3[i];
        out.base.actor_logits[i] = h_actor_logits[i];
    }
    out.base.best_idx = static_cast<int>(meta4[0] + 0.5F);
    out.base.best_mahcu_action = static_cast<int>(meta4[1] + 0.5F);
    out.base.v_god = meta4[2];
    out.base.v_clairvoyant = meta4[2];
    out.oorasu_active = (meta4[3] > 0.5F);
    if (cfg.enable_agari_certified) {
        for (int i = 0; i < A; ++i) {
            const int kind = static_cast<int>(
                h_desc_i8[static_cast<Sz>(i) * 16U + mahcu::token_wire_detail::kActionKind]
            );
            if (kind == mahcu::token_wire_detail::kKindRon &&
                oorasu.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
                break;
            }
            if (kind == mahcu::token_wire_detail::kKindTsumo) {
                if (oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                    out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
                    break;
                }
                if (A >= 2 && oorasu.live_wall > 0U &&
                    oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
                    out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
                }
            }
        }
    }
    return out;
}

V72SearchR34Result V72SearchR34Engine::search_state(
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const mahcu::State& root_state,
    const V72SearchR34Config& cfg,
    cudaStream_t stream
) {
    struct R34PinStage {
        V72OorasuState oorasu{};
        mahcu::DealInTable34 dealin34{};
        float rows4[4]{};
        float cols37[37]{};
        std::uint8_t forbid[4 * 37]{};
        std::int8_t desc_d[kMaxAct * 16]{};
        std::int8_t desc_c[kMaxAct * 16]{};
        std::int32_t evl = 0;
        float q_in[kMaxAct]{};
        float actor_in[kMaxAct]{};
        float q_out[kMaxAct]{};
        float sigma_out[kMaxAct]{};
        float meta4[4]{};
        std::int32_t cands[16]{};
    };

    static_assert(sizeof(R34PinStage) <= 16384U, "R34PinStage fits in 16KB pinned slab");
    auto& stg = *static_cast<R34PinStage*>(h_stage_pin_);

    // Propagate VR-1B privq_factorization_a across ALL Rung-1/2/3/4 privileged encodings.
    const bool eff_fact_a = cfg.privq_factorization_a ||
        mahcu::cuda_detail::get_packet_v72_priv_factorization_a_tls() ||
        model_cfg_has_fact_a_r34(privq_opt);
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(eff_fact_a);

    // 1. Extract public-only Oorasu metadata + exact unseen conservation row/col sums (ZERO leakage!)
    v72_extract_public_search_state(
        root_state,
        host_tables_view_,
        stg.oorasu,
        stg.rows4,
        stg.cols37
    );
    const bool is_oorasu = (stg.oorasu.round_num >= 7U);

    // Populate hard public forbid_4x37_opt from unseen[f] == 0 and empty-zone constraints.
    for (int z = 0; z < 4; ++z) {
        const bool z_empty = (stg.rows4[z] <= 0.5F);
        for (int f = 0; f < 37; ++f) {
            stg.forbid[z * 37 + f] = (z_empty || stg.cols37[f] <= 0.5F) ? 1U : 0U;
        }
    }

    // 2. Encode root public [39, 128] wire + legal descriptors + public events on GPU (B=1)
    batch_root1_->upload_state_broadcast_async(root_state, 1, stream);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_root_tok71_;
    pv.desc_i8 = d_root_desc_d_;
    pv.tok_v72_pub_bf16 = d_root_tok72_;
    pv.events_u32 = actor.cfg.enable_event_gru ? d_root_ev_ : nullptr;
    pv.event_lens = actor.cfg.enable_event_gru ? d_root_evl_ : nullptr;
    batch_root1_->encode_packet_v72_dense_async(pv, stream);
    ck(cudaMemcpyAsync(d_root_rows4_, stg.rows4, 16U, cudaMemcpyHostToDevice, stream), "r34 rows");
    ck(cudaMemcpyAsync(d_root_cols37_, stg.cols37, 148U, cudaMemcpyHostToDevice, stream),
       "r34 cols");
    ck(cudaMemcpyAsync(d_root_forbid_, stg.forbid, 148U, cudaMemcpyHostToDevice, stream),
       "r34 forbid");

    ck(cudaMemcpyAsync(
           stg.desc_d,
           d_root_desc_d_,
           sizeof(stg.desc_d),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 dd");
    ck(cudaMemcpyAsync(&stg.evl, d_root_evl_, 4U, cudaMemcpyDeviceToHost, stream), "r34 evl");
    ck(cudaStreamSynchronize(stream), "r34 root sync");

    int A = 0;
    int cand_mahcu_all[kMaxAct]{};
    int ron_idx = -1;
    int tsumo_idx = -1;
    for (int a = 0; a < kMaxAct; ++a) {
        if (stg.desc_d[a * 16] >= 0) {
            std::memcpy(stg.desc_c + A * 16, stg.desc_d + a * 16, 16U);
            const int ma = static_cast<int>(stg.desc_d[a * 16]);
            cand_mahcu_all[A] = ma;
            if (ma == mahcu::kActionRon) {
                ron_idx = A;
            } else if (ma == mahcu::kActionTsumo) {
                tsumo_idx = A;
            }
            ++A;
        }
    }
    A = std::max(1, A);
    ck(cudaMemcpyAsync(
           d_root_desc_c_,
           stg.desc_c,
           static_cast<Sz>(A) * 16U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 dc h2d");

    const float* d_eq_root_opt = nullptr;
    if (cfg.beta > 0.0F && cfg.eq_logits_host_opt != nullptr) {
        ck(cudaMemcpyAsync(
               d_root_eq_logits_,
               cfg.eq_logits_host_opt,
               static_cast<Sz>(A) * 4U,
               cudaMemcpyHostToDevice,
               stream
           ),
           "r34 eq h2d");
        d_eq_root_opt = d_root_eq_logits_;
    }

    const int root_ev_len = std::clamp(static_cast<int>(stg.evl), 0, kV72MaxEvents);
    V72SearchStateInput st_in{};
    st_in.tok_v72_pub_bf16 = reinterpret_cast<const Bf16*>(d_root_tok72_);
    st_in.desc_i8 = d_root_desc_c_;
    st_in.legal_count = A;
    st_in.events_u32 = d_root_ev_;
    st_in.event_len = root_ev_len;
    st_in.row_sums_4 = d_root_rows4_;
    st_in.col_sums_37 = d_root_cols37_;
    st_in.forbid_4x37_opt = d_root_forbid_;
    st_in.eq_logits_opt = d_eq_root_opt;

    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    const int hero_seat_i = static_cast<int>(stg.oorasu.hero_seat) & 3;
    const Scores4 root_sc4{
        stg.oorasu.scores[0],
        stg.oorasu.scores[1],
        stg.oorasu.scores[2],
        stg.oorasu.scores[3]
    };
    const U32 root_iw_pack = static_cast<U32>(stg.oorasu.init_wind[0] & 3U) |
        (static_cast<U32>(stg.oorasu.init_wind[1] & 3U) << 8U) |
        (static_cast<U32>(stg.oorasu.init_wind[2] & 3U) << 16U) |
        (static_cast<U32>(stg.oorasu.init_wind[3] & 3U) << 24U);
    const int root_hero_rank = compute_rank_s4(root_sc4, root_iw_pack, hero_seat_i);
    int root_opp_riichi_cnt = 0;
    for (int rel = 1; rel <= 3; ++rel) {
        if (root_state.players.riichi[(hero_seat_i + rel) & 3] != 0) {
            ++root_opp_riichi_cnt;
        }
    }

    auto fill_override_diag = [&](V72SearchR34Result& out_res,
                                  int chall_idx_arg,
                                  int worlds_valid_arg,
                                  int worlds_total_arg,
                                  int r_depth_arg,
                                  float tau_arg,
                                  bool has_r3,
                                  bool has_r4,
                                  float paired_se_arg,
                                  float paired_z_raw_arg) {
        V72OverrideGateRecord rec{};
        int p_idx = 0;
        float mp_a = out_res.base.actor_logits[0];
        for (int i = 1; i < A; ++i) {
            if (out_res.base.actor_logits[i] > mp_a) {
                mp_a = out_res.base.actor_logits[i];
                p_idx = i;
            }
        }
        float sum_e = 0.0F;
        for (int i = 0; i < A; ++i) {
            sum_e += std::exp(out_res.base.actor_logits[i] - mp_a);
        }
        const float lzp_a = mp_a + std::log(std::max(sum_e, 1.0e-30F));
        const float inv_s = 1.0F / std::max(sum_e, 1.0e-30F);
        float top2_p = 0.0F;
        float second_logit = -1.0e30F;
        float ent = 0.0F;
        for (int i = 0; i < A; ++i) {
            const float lp = out_res.base.actor_logits[i] - lzp_a;
            const float pi = std::exp(out_res.base.actor_logits[i] - mp_a) * inv_s;
            if (pi > 1.0e-30F) {
                ent -= pi * lp;
            }
            if (i != p_idx && out_res.base.actor_logits[i] > second_logit) {
                second_logit = out_res.base.actor_logits[i];
                top2_p = pi;
            }
        }
        const int c_idx = std::clamp(chall_idx_arg, 0, A - 1);
        const int f_idx = std::clamp(out_res.base.best_idx, 0, A - 1);
        auto kind_of = [&](int idx) -> int {
            return static_cast<int>(
                stg.desc_c[static_cast<Sz>(idx) * 16U + mahcu::token_wire_detail::kActionKind]
            );
        };
        auto dealin_of = [&](int idx) -> float {
            if (!has_r3) {
                return 0.0F;
            }
            const std::int8_t* d = stg.desc_c + static_cast<Sz>(idx) * 16U;
            const int kind = static_cast<int>(d[mahcu::token_wire_detail::kActionKind]);
            const int face = static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryFace]);
            const bool disc_like =
                (kind == mahcu::token_wire_detail::kKindDiscard ||
                 kind == mahcu::token_wire_detail::kKindTsumogiri ||
                 kind == mahcu::token_wire_detail::kKindRiichiDiscard);
            return (disc_like && face >= 0 && face < 34) ? out_res.dealin34.deal_in_prob[face]
                                                         : 0.0F;
        };

        rec.prior_idx = p_idx;
        rec.prior_mahcu_action = cand_mahcu_all[p_idx];
        rec.challenger_idx = c_idx;
        rec.challenger_mahcu_action = cand_mahcu_all[c_idx];
        rec.final_mahcu_action = cand_mahcu_all[f_idx];
        rec.action_kind_prior = kind_of(p_idx);
        rec.action_kind_challenger = kind_of(c_idx);
        rec.would_override = (c_idx != p_idx);
        rec.did_override = (f_idx != p_idx);
        rec.prior_top1_prob = inv_s;
        rec.prior_top2_prob = (A >= 2) ? top2_p : 0.0F;
        rec.prior_entropy = std::max(0.0F, ent);
        rec.prior_log_gap = (A >= 2) ? std::max(0.0F, mp_a - second_logit) : 0.0F;
        rec.num_legal_actions = A;
        rec.q_r3_gap = has_r3 ? (out_res.q_r3[c_idx] - out_res.q_r3[p_idx])
                              : (out_res.base.q_bar[c_idx] - out_res.base.q_bar[p_idx]);
        rec.q_r4_gap = has_r4 ? (out_res.q_r4[c_idx] - out_res.q_r4[p_idx]) : 0.0F;
        const float q_gap_use = has_r4 ? rec.q_r4_gap : rec.q_r3_gap;
        const float lp_c = out_res.base.actor_logits[c_idx] - lzp_a;
        const float lp_p = out_res.base.actor_logits[p_idx] - lzp_a;
        rec.god_score_gap = (tau_arg > 1.0e-5F) ? (tau_arg * (lp_c - lp_p) + q_gap_use) : q_gap_use;
        rec.paired_se = paired_se_arg;
        rec.paired_z_raw = paired_z_raw_arg;
        rec.sparta_z_vs_prior = out_res.sparta_z_vs_prior;
        rec.jensen_gap = out_res.base.jensen_gap;
        rec.worlds_valid = worlds_valid_arg;
        rec.worlds_total = worlds_total_arg;
        rec.rollout_depth = r_depth_arg;
        rec.rollout_plies = out_res.total_rollout_plies;
        rec.tau_used = tau_arg;
        rec.round_num = static_cast<int>(stg.oorasu.round_num);
        rec.honba = static_cast<int>(stg.oorasu.honba);
        rec.kyotaku = static_cast<int>(stg.oorasu.kyotaku);
        rec.live_wall = static_cast<int>(stg.oorasu.live_wall);
        rec.hero_rank = root_hero_rank;
        rec.is_oorasu = is_oorasu;
        rec.opp_riichi_count = root_opp_riichi_cnt;
        rec.hero_riichi = (stg.oorasu.hero_riichi != 0U);
        rec.dealin_prob_prior = dealin_of(p_idx);
        rec.dealin_prob_challenger = dealin_of(c_idx);
        rec.agari_cert_applied = out_res.agari_cert_applied;
        rec.bayes_beta_star = out_res.bayes_beta_star;
        rec.bayes_ess_ratio = out_res.bayes_ess_ratio;
        rec.bayes_n_events = out_res.bayes_n_events;
        rec.bayes_ms = out_res.bayes_ms;
        out_res.override_diag = rec;
    };

    // Exact AgariOrder.CERTIFIED detection (CERT_TOP on Tsumo + non-dealer Ron;
    // STRICTLY Tsumo-only CERT_BOTTOM when live_wall > 0 — NEVER on Ron!).
    int cert_top_idx = -1;
    int cert_bottom_idx = -1;
    if (cfg.enable_agari_certified) {
        if (tsumo_idx >= 0 &&
            stg.oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
            cert_top_idx = tsumo_idx;
        } else if (
            ron_idx >= 0 && stg.oorasu.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)
        ) {
            cert_top_idx = ron_idx;
        }
        if (cert_top_idx < 0 && A >= 2 && tsumo_idx >= 0 && stg.oorasu.live_wall > 0U &&
            stg.oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
            cert_bottom_idx = tsumo_idx;
        }
    }

    auto apply_cert_bottom_mask = [&](V72SearchR34Result& out_res) {
        if (cert_bottom_idx < 0 || A < 2) {
            return;
        }
        out_res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
        out_res.base.sigma_star[cert_bottom_idx] = 0.0F;
        float sm = 0.0F;
        int best_i = (cert_bottom_idx == 0) ? 1 : 0;
        float best_p = -1.0F;
        for (int i = 0; i < A; ++i) {
            if (i == cert_bottom_idx) {
                continue;
            }
            sm += out_res.base.sigma_star[i];
            if (out_res.base.sigma_star[i] > best_p) {
                best_p = out_res.base.sigma_star[i];
                best_i = i;
            }
        }
        if (sm > 1.0e-30F) {
            const float inv = 1.0F / sm;
            for (int i = 0; i < A; ++i) {
                out_res.base.sigma_star[i] *= inv;
            }
        } else {
            best_i = (cert_bottom_idx == 0) ? 1 : 0;
            float best_l = -1.0e30F;
            for (int i = 0; i < A; ++i) {
                if (i != cert_bottom_idx && out_res.base.actor_logits[i] > best_l) {
                    best_l = out_res.base.actor_logits[i];
                    best_i = i;
                }
            }
            out_res.base.sigma_star[best_i] = 1.0F;
        }
        out_res.base.best_idx = best_i;
        out_res.base.best_mahcu_action = cand_mahcu_all[best_i];
    };

    if (cert_top_idx >= 0) {
        V72SearchR34Result cert_out{};
        cert_out.base.num_actions = A;
        cert_out.base.best_idx = cert_top_idx;
        cert_out.base.best_mahcu_action = cand_mahcu_all[cert_top_idx];
        cert_out.base.sigma_star[cert_top_idx] = 1.0F;
        cert_out.base.q_bar[cert_top_idx] = payoff_vec.u[0];
        cert_out.base.v_god = payoff_vec.u[0];
        cert_out.base.v_clairvoyant = payoff_vec.u[0];
        cert_out.q_r3[cert_top_idx] = payoff_vec.u[0];
        cert_out.q_r4[cert_top_idx] = payoff_vec.u[0];
        cert_out.oorasu_active = is_oorasu;
        cert_out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
        fill_override_diag(cert_out, cert_top_idx, 0, 0, 0, cfg.tau, false, false, 0.0F, 0.0F);
        return cert_out;
    }

    // 3. VoI fast check via Rung-0 when forced (A==1) or Rung0 requested
    if (A == 1 || cfg.rung == V72Rung::Rung0 || privq_opt == nullptr) {
        V72SearchR34Result out{};
        V72SearchConfig bc{
            V72SearchMode::Rung0,
            0,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed,
            payoff_vec
        };
        out.base = base_.search_decision(actor, nullptr, nullptr, st_in, bc, stream);
        out.voi_skipped = (A == 1 && cfg.rung != V72Rung::Rung0);
        out.oorasu_active = is_oorasu;
        apply_cert_bottom_mask(out);
        fill_override_diag(out, out.base.best_idx, 0, 0, 0, cfg.tau, false, false, 0.0F, 0.0F);
        return out;
    }

    // 3b. High-confidence non-Oorasu VoI shortcut: check 0-ply Actor BEFORE running 1-ply
    //     B-Net/PrivQCritic so a skipped move ALWAYS returns the exact original actor decision
    //     (never an unconfirmed 1-ply critic override!) and saves ~95% GPU compute on trivial turns.
    if (cfg.rung > V72Rung::Rung2BNet && !is_oorasu && cert_bottom_idx < 0 &&
        cfg.voi_skip_prob <= 1.0F) {
        V72SearchConfig r0_cfg{
            V72SearchMode::Rung0,
            0,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed,
            payoff_vec
        };
        const V72SearchResult r0 =
            base_.search_decision(actor, nullptr, nullptr, st_in, r0_cfg, stream);
        float mx = r0.actor_logits[0];
        for (int i = 1; i < A; ++i) {
            mx = std::max(mx, r0.actor_logits[i]);
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            sm += std::exp(r0.actor_logits[i] - mx);
        }
        const float max_prior_p = 1.0F / std::max(sm, 1.0e-30F);
        if (max_prior_p >= cfg.voi_skip_prob) {
            V72SearchR34Result skipped{};
            skipped.base = r0;
            skipped.voi_skipped = true;
            skipped.oorasu_active = false;
            fill_override_diag(
                skipped,
                skipped.base.best_idx,
                0,
                0,
                0,
                cfg.tau,
                false,
                false,
                0.0F,
                0.0F
            );
            return skipped;
        }
    }

    // 4. Run Rung-1 or Rung-2 base search (Actor 0-ply + K worlds + 1-ply PrivQCritic)
    const int base_req_k =
        (cfg.screen_worlds > cfg.num_worlds) ? cfg.screen_worlds : cfg.num_worlds;
    const int req_k =
        cfg.enable_bayes_reweight ? std::max(base_req_k, 2 * cfg.num_worlds) : base_req_k;
    const int K = std::clamp(req_k, 1, max_worlds_);
    const V72SearchMode base_mode = (cfg.rung == V72Rung::Rung1B1 || bnet_opt == nullptr)
        ? V72SearchMode::Rung1B1
        : V72SearchMode::Rung2BNet;
    V72SearchConfig bc{base_mode, K, cfg.tau, cfg.beta, cfg.world_temp, cfg.rng_seed, payoff_vec};
    V72SearchR34Result res{};
    res.base = base_.search_decision(actor, privq_opt, bnet_opt, st_in, bc, stream);
    res.oorasu_active = is_oorasu;

    auto cfg_matches_fast = [&](const V72ModelConfig& rc) noexcept -> bool {
        return rc.width == fast_cfg_.width && rc.depth == fast_cfg_.depth &&
            rc.heads == fast_cfg_.heads && rc.head_dim == fast_cfg_.head_dim &&
            rc.swiglu_ff == fast_cfg_.swiglu_ff &&
            rc.enable_attn_res == fast_cfg_.enable_attn_res &&
            rc.enable_event_gru == fast_cfg_.enable_event_gru &&
            rc.enable_graph_bias == fast_cfg_.enable_graph_bias &&
            rc.enable_smolgen == fast_cfg_.enable_smolgen &&
            rc.rec_core_start == fast_cfg_.rec_core_start &&
            rc.rec_core_len == fast_cfg_.rec_core_len && rc.rec_loops == fast_cfg_.rec_loops;
    };

    const int worlds_valid_reported = std::max(0, K - res.base.riichi_invalid_worlds);
    // Graceful valid_cnt == 0 fallback: when all K worlds failed hard Riichi legality validation,
    // NEVER resurrect invalid worlds under Bayesian tempering — return exact Rung-0 Actor prior.
    if (worlds_valid_reported == 0) {
        apply_cert_bottom_mask(res);
        fill_override_diag(res, res.base.best_idx, 0, K, 0, cfg.tau, false, false, 0.0F, 0.0F);
        return res;
    }

    int K_eff = K;
    const int* d_valid_perm = nullptr;
    std::vector<int> valid_worlds(static_cast<Sz>(K));
    std::iota(valid_worlds.begin(), valid_worlds.end(), 0);
    bool bayes_reweighted = false;
    bool q_kxa_downloaded = false;

    // 4b. Opt-in Partial-History Residual ESS-Tempered Bayesian Reweighting:
    //     Reconstruct causally airtight pre-event states (frozen Riichi decl / latest non-Riichi
    //     discard with 0 intermediate draws), subtract exact B1_CD1 partial-history log-ratio
    //     (log q_B1(w_k|H_post(e)) - log q_B1(w_k|H_pre(e))) to prevent double-counting observed
    //     public actions already conditioned on by B-Net/B1, accumulate v7.2-Fast opponent-action
    //     log-likelihoods strictly over valid worlds (invalid worlds hard-masked to -INFINITY),
    //     auto-temper via 1-warp 12-step bisection s.t. ESS(beta*) >= bayes_ess_floor * K_valid,
    //     reweight Rung-2/3 Q, and systematically resample strictly from valid worlds for CRN!
    if (cfg.enable_bayes_reweight && K >= 2 && base_.last_worlds_dev() != nullptr) {
        const V72ModelParams* ll_model = (fast_opt != nullptr && cfg_matches_fast(fast_opt->cfg))
            ? fast_opt
            : (cfg_matches_fast(actor.cfg) ? &actor : nullptr);
        const auto crit_events =
            select_causal_bayes_events(root_state, hero_seat_i, cfg.bayes_max_events);
        if (ll_model != nullptr && !crit_events.empty()) {
            const auto t_b0 = std::chrono::steady_clock::now();
            const int n_ev = static_cast<int>(crit_events.size());
            ck(cudaMemcpyAsync(
                   h_worlds_pin_,
                   base_.last_worlds_dev(),
                   static_cast<Sz>(K) * 148U,
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "bayes worlds d2h");
            if (base_.last_world_valid_dev() != nullptr) {
                ck(cudaMemcpyAsync(
                       h_world_valid_pin_,
                       base_.last_world_valid_dev(),
                       static_cast<Sz>(K) * sizeof(std::uint8_t),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes wvalid d2h");
            }
            ck(cudaStreamSynchronize(stream), "bayes worlds sync");

            std::vector<int> valid_world_ids;
            valid_world_ids.reserve(static_cast<Sz>(K));
            for (int k = 0; k < K; ++k) {
                const bool is_ok =
                    (base_.last_world_valid_dev() == nullptr) || (h_world_valid_pin_[k] != 0U);
                if (is_ok) {
                    valid_world_ids.push_back(k);
                }
            }

            if (!valid_world_ids.empty()) {
                // Step A: Partial-History Residual prior-delta pass over 2 * n_ev <= 6 states.
                // Evaluates B1_CD1 wall-referenced log-potential delta strictly across each event
                // H_pre(e) -> H_post(e) using `actor` (the model that sampled the worlds) whenever
                // `actor` fits `ws_fast_`, falling back to `ll_model` only on cross-arch splits.
                std::vector<float> h_prior_delta(static_cast<Sz>(K), 0.0F);
                const V72ModelParams* prior_b1_model =
                    (!actor.cfg.is_priv_qcritic && cfg_matches_fast(actor.cfg)) ? &actor : ll_model;
                const int pair_n = 2 * n_ev;
                if (!prior_b1_model->cfg.is_priv_qcritic && pair_n <= max_roll_lanes_) {
                    std::vector<mahcu::State> pair_states(static_cast<Sz>(pair_n));
                    for (int e_i = 0; e_i < n_ev; ++e_i) {
                        const auto& ev = crit_events[static_cast<Sz>(e_i)];
                        mahcu::State pre_h = ev.pre_state;
                        prepare_bayes_hero_public_state(pre_h, hero_seat_i);
                        pair_states[static_cast<Sz>(2 * e_i)] = pre_h;

                        mahcu::State post_h{};
                        build_bayes_post_event_state(ev, root_state, post_h);
                        prepare_bayes_hero_public_state(post_h, hero_seat_i);
                        pair_states[static_cast<Sz>(2 * e_i + 1)] = post_h;
                    }
                    batch_roll_->upload_states_async(pair_states.data(), pair_n, stream);
                    mahcu::PacketV72DenseViews ppv{};
                    ppv.tok_v71_bf16 = d_roll_tok71_;
                    ppv.desc_i8 = d_roll_desc_d_;
                    ppv.tok_v72_pub_bf16 = d_roll_tok72_;
                    ppv.events_u32 = prior_b1_model->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
                    ppv.event_lens = prior_b1_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
                    batch_roll_->encode_packet_v72_dense_async(ppv, stream, pair_n);
                    ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "bayes prior ztc");
                    const U32 p_cap =
                        static_cast<U32>(pair_n) * static_cast<U32>(mahcu::kMaxActions);
                    v72_r4_compact_desc_kernel<<<
                        static_cast<unsigned int>((pair_n + 3) / 4),
                        128U,
                        0U,
                        stream>>>(
                        {d_roll_desc_d_,
                         prior_b1_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                         nullptr,
                         nullptr,
                         d_roll_desc_c_,
                         d_roll_offs_,
                         d_roll_lc_,
                         d_roll_tc2_,
                         pair_n,
                         p_cap}
                    );
                    ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream),
                       "bayes prior tc d2h");
                    ck(cudaStreamSynchronize(stream), "bayes prior tc sync");
                    const int p_tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], p_cap));
                    if (p_tc > 0) {
                        const int p_ev =
                            std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
                        V72ForwardInput fin_p{};
                        fin_p.batch = pair_n;
                        fin_p.total_cands = p_tc;
                        fin_p.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
                        fin_p.desc_i8 = d_roll_desc_c_;
                        fin_p.offsets = d_roll_offs_;
                        fin_p.legal_count = d_roll_lc_;
                        fin_p.events_u32 = (prior_b1_model->cfg.enable_event_gru && p_ev > 0)
                            ? d_roll_ev_
                            : nullptr;
                        fin_p.event_lens = (prior_b1_model->cfg.enable_event_gru && p_ev > 0)
                            ? d_roll_evl_
                            : nullptr;
                        fin_p.event_seq_len =
                            (prior_b1_model->cfg.enable_event_gru && p_ev > 0) ? p_ev : 0;
                        fin_p.event_stride =
                            (prior_b1_model->cfg.enable_event_gru && p_ev > 0) ? kV72MaxEvents : 0;
                        fin_p.skip_value_head = true;
                        fin_p.skip_belief_heads = false;
                        V72ForwardOutput fout_p{};
                        v72_model_forward(*prior_b1_model, ws_fast_, fin_p, fout_p, false, stream);
                        if (fout_p.b1_logits != nullptr) {
                            std::vector<float> h_b1_pair(static_cast<Sz>(pair_n) * 148U, 0.0F);
                            ck(cudaMemcpyAsync(
                                   h_b1_pair.data(),
                                   fout_p.b1_logits,
                                   h_b1_pair.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "bayes prior b1 d2h");
                            ck(cudaStreamSynchronize(stream), "bayes prior b1 sync");
                            const double inv_wt =
                                1.0 / static_cast<double>(std::max(cfg.world_temp, 0.05F));
                            for (int e_i = 0; e_i < n_ev; ++e_i) {
                                const int opp = crit_events[static_cast<Sz>(e_i)].opp & 3;
                                const int rel_z = ((opp - hero_seat_i + 4) & 3) - 1;
                                if (rel_z < 0 || rel_z >= 3) {
                                    continue;
                                }
                                const float* pre_l =
                                    h_b1_pair.data() + static_cast<Sz>(2 * e_i) * 148U;
                                const float* post_l =
                                    h_b1_pair.data() + static_cast<Sz>(2 * e_i + 1) * 148U;
                                double dtheta[37]{};
                                for (int f = 0; f < 37; ++f) {
                                    const double pre_r =
                                        static_cast<double>(pre_l[rel_z * 37 + f]) -
                                        static_cast<double>(pre_l[3 * 37 + f]);
                                    const double post_r =
                                        static_cast<double>(post_l[rel_z * 37 + f]) -
                                        static_cast<double>(post_l[3 * 37 + f]);
                                    const double d = inv_wt * (post_r - pre_r);
                                    dtheta[f] = std::isfinite(d) ? d : 0.0;
                                }
                                for (const int wk : valid_world_ids) {
                                    const std::uint8_t* wz = h_worlds_pin_ +
                                        static_cast<Sz>(wk) * 148U + static_cast<Sz>(rel_z) * 37U;
                                    double dq = 0.0;
                                    for (int f = 0; f < 37; ++f) {
                                        if (wz[f] != 0U) {
                                            dq += static_cast<double>(wz[f]) * dtheta[f];
                                        }
                                    }
                                    if (std::isfinite(dq)) {
                                        h_prior_delta[static_cast<Sz>(wk)] -=
                                            static_cast<float>(dq);
                                    }
                                }
                            }
                        }
                    }
                }

                // Upload Partial-History Residual baseline via free `d_bayes_w_` scratch and
                // hard-mask invalid Riichi worlds to -INFINITY in `d_bayes_ll_`.
                ck(cudaMemcpyAsync(
                       d_bayes_w_,
                       h_prior_delta.data(),
                       static_cast<Sz>(K) * sizeof(float),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "bayes prior delta h2d");
                v72_r34_bayes_init_ll_kernel<<<
                    static_cast<unsigned int>((K + 255) / 256),
                    256U,
                    0U,
                    stream>>>({base_.last_world_valid_dev(), d_bayes_w_, d_bayes_ll_, K});

                // Step B: Evaluate causal opponent-action log-likelihoods strictly on valid worlds.
                const int n_valid = static_cast<int>(valid_world_ids.size());
                const int total_evals = n_ev * n_valid;
                std::vector<mahcu::State> chunk_states;
                std::vector<std::int32_t> chunk_tgts;
                std::vector<int> chunk_widx;
                chunk_states.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));
                chunk_tgts.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));
                chunk_widx.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));

                for (int off = 0; off < total_evals; off += max_roll_lanes_) {
                    const int chunk_n = std::min(max_roll_lanes_, total_evals - off);
                    chunk_states.resize(static_cast<Sz>(chunk_n));
                    chunk_tgts.resize(static_cast<Sz>(chunk_n));
                    chunk_widx.resize(static_cast<Sz>(chunk_n));
                    for (int i = 0; i < chunk_n; ++i) {
                        const int flat = off + i;
                        const int e_i = flat / n_valid;
                        const int wk = valid_world_ids[static_cast<Sz>(flat - e_i * n_valid)];
                        populate_bayes_pre_event_world_state(
                            crit_events[static_cast<Sz>(e_i)],
                            h_worlds_pin_ + static_cast<Sz>(wk) * 148U,
                            hero_seat_i,
                            host_tables_view_,
                            chunk_states[static_cast<Sz>(i)]
                        );
                        chunk_tgts[static_cast<Sz>(i)] = static_cast<std::int32_t>(
                            crit_events[static_cast<Sz>(e_i)].target_mahcu_act
                        );
                        chunk_widx[static_cast<Sz>(i)] = wk;
                    }
                    batch_roll_->upload_states_async(chunk_states.data(), chunk_n, stream);
                    mahcu::PacketV72DenseViews bpv{};
                    bpv.tok_v71_bf16 = d_roll_tok71_;
                    bpv.desc_i8 = d_roll_desc_d_;
                    bpv.tok_v72_pub_bf16 = d_roll_tok72_;
                    bpv.events_u32 = ll_model->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
                    bpv.event_lens = ll_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
                    batch_roll_->encode_packet_v72_dense_async(bpv, stream, chunk_n);
                    ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "bayes ztc");
                    const U32 b_cap =
                        static_cast<U32>(chunk_n) * static_cast<U32>(mahcu::kMaxActions);
                    v72_r4_compact_desc_kernel<<<
                        static_cast<unsigned int>((chunk_n + 3) / 4),
                        128U,
                        0U,
                        stream>>>(
                        {d_roll_desc_d_,
                         ll_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                         nullptr,
                         nullptr,
                         d_roll_desc_c_,
                         d_roll_offs_,
                         d_roll_lc_,
                         d_roll_tc2_,
                         chunk_n,
                         b_cap}
                    );
                    ck(cudaMemcpyAsync(
                           d_bayes_tgt_act_,
                           chunk_tgts.data(),
                           static_cast<Sz>(chunk_n) * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice,
                           stream
                       ),
                       "bayes tgt h2d");
                    ck(cudaMemcpyAsync(
                           d_bayes_world_idx_,
                           chunk_widx.data(),
                           static_cast<Sz>(chunk_n) * sizeof(int),
                           cudaMemcpyHostToDevice,
                           stream
                       ),
                       "bayes widx h2d");
                    ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream),
                       "bayes tc d2h");
                    ck(cudaStreamSynchronize(stream), "bayes tc sync");
                    const int b_tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], b_cap));
                    if (b_tc > 0) {
                        const int b_ev =
                            std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
                        V72ForwardInput fin_b{};
                        fin_b.batch = chunk_n;
                        fin_b.total_cands = b_tc;
                        fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
                        fin_b.desc_i8 = d_roll_desc_c_;
                        fin_b.offsets = d_roll_offs_;
                        fin_b.legal_count = d_roll_lc_;
                        fin_b.events_u32 =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? d_roll_ev_ : nullptr;
                        fin_b.event_lens =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? d_roll_evl_ : nullptr;
                        fin_b.event_seq_len =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? b_ev : 0;
                        fin_b.event_stride =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? kV72MaxEvents : 0;
                        fin_b.skip_value_head = true;
                        fin_b.skip_belief_heads = true;
                        V72ForwardOutput fout_b{};
                        v72_model_forward(*ll_model, ws_fast_, fin_b, fout_b, false, stream);
                        v72_r34_bayes_accum_ll_kernel<<<
                            static_cast<unsigned int>((chunk_n + 255) / 256),
                            256U,
                            0U,
                            stream>>>(
                            {fout_b.action_logits,
                             d_roll_desc_c_,
                             d_roll_offs_,
                             d_roll_lc_,
                             d_bayes_tgt_act_,
                             d_bayes_world_idx_,
                             d_bayes_ll_,
                             chunk_n,
                             cfg.bayes_eps_opp}
                        );
                    }
                }

                // Step C: Hard-excluded ESS auto-tempering over valid worlds only.
                v72_bayes_auto_temper_gpu(
                    d_bayes_ll_,
                    K,
                    cfg.bayes_ess_floor,
                    d_bayes_w_,
                    d_bayes_meta2_,
                    stream
                );
                ck(cudaMemcpyAsync(
                       h_bayes_w_pin_,
                       d_bayes_w_,
                       static_cast<Sz>(K) * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes w d2h");
                ck(cudaMemcpyAsync(
                       h_bayes_meta2_pin_,
                       d_bayes_meta2_,
                       2U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes m2 d2h");
                if (base_.last_q_kxa_dev() != nullptr) {
                    ck(cudaMemcpyAsync(
                           h_q_kxa_pin_,
                           base_.last_q_kxa_dev(),
                           static_cast<Sz>(K) * static_cast<Sz>(A) * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "bayes qkxa d2h");
                    q_kxa_downloaded = true;
                }
                ck(cudaStreamSynchronize(stream), "bayes final sync");

                // Build strictly valid FP64-normalized resampling pool (0.0% invalid mass always!).
                std::vector<int> pool_idx;
                std::vector<double> pool_w;
                pool_idx.reserve(valid_world_ids.size());
                pool_w.reserve(valid_world_ids.size());
                double w_valid_sum = 0.0;
                for (const int wk : valid_world_ids) {
                    const double wv = static_cast<double>(h_bayes_w_pin_[wk]);
                    if (std::isfinite(wv) && wv > 0.0) {
                        pool_idx.push_back(wk);
                        pool_w.push_back(wv);
                        w_valid_sum += wv;
                    }
                }
                if (pool_idx.empty() || !(w_valid_sum > 1.0e-30)) {
                    pool_idx = valid_world_ids;
                    pool_w.assign(pool_idx.size(), 1.0 / static_cast<double>(pool_idx.size()));
                } else {
                    const double inv_ws = 1.0 / w_valid_sum;
                    for (double& wv : pool_w) {
                        wv *= inv_ws;
                    }
                }

                // Weighted expectation Q_hat_R23(a) = sum_{k valid} w_k(beta*) * Q_priv(w_k, a)
                if (q_kxa_downloaded) {
                    for (int a = 0; a < A; ++a) {
                        double acc = 0.0;
                        for (Sz p = 0U; p < pool_idx.size(); ++p) {
                            const int wk = pool_idx[p];
                            acc += pool_w[p] *
                                static_cast<double>(h_q_kxa_pin_
                                                        [static_cast<Sz>(wk) * static_cast<Sz>(A) +
                                                         static_cast<Sz>(a)]);
                        }
                        res.base.q_bar[a] = static_cast<float>(acc);
                    }
                    // Recompute exact God-Equation policy over weighted Q_bar.
                    const float tb = std::max(cfg.tau + std::max(0.0F, cfg.beta), 1.0e-6F);
                    const float w_pi_b = cfg.tau / tb;
                    const float w_eq_b = std::max(0.0F, cfg.beta) / tb;
                    const float inv_tb_b = 1.0F / tb;
                    float mp_b = res.base.actor_logits[0];
                    float me_b = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[0]
                                                                     : res.base.actor_logits[0];
                    for (int a = 1; a < A; ++a) {
                        mp_b = std::max(mp_b, res.base.actor_logits[a]);
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        me_b = std::max(me_b, e_v);
                    }
                    float sp_b = 0.0F;
                    float se_b = 0.0F;
                    for (int a = 0; a < A; ++a) {
                        sp_b += std::exp(res.base.actor_logits[a] - mp_b);
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        se_b += std::exp(e_v - me_b);
                    }
                    const float lzp_b = mp_b + std::log(std::max(sp_b, 1.0e-30F));
                    const float lze_b = me_b + std::log(std::max(se_b, 1.0e-30F));
                    float sc_b[kMaxAct]{};
                    float mx_b = -1.0e30F;
                    int best_b = 0;
                    for (int a = 0; a < A; ++a) {
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        sc_b[a] = w_pi_b * (res.base.actor_logits[a] - lzp_b) +
                            w_eq_b * (e_v - lze_b) + res.base.q_bar[a] * inv_tb_b;
                        if (sc_b[a] > mx_b) {
                            mx_b = sc_b[a];
                            best_b = a;
                        }
                    }
                    float sm_b = 0.0F;
                    for (int a = 0; a < A; ++a) {
                        res.base.sigma_star[a] = std::exp(std::max(-60.0F, sc_b[a] - mx_b));
                        sm_b += res.base.sigma_star[a];
                    }
                    const float inv_smb = 1.0F / std::max(sm_b, 1.0e-30F);
                    for (int a = 0; a < A; ++a) {
                        res.base.sigma_star[a] *= inv_smb;
                    }
                    res.base.best_idx = best_b;
                    res.base.best_mahcu_action = cand_mahcu_all[best_b];
                    res.base.v_god = tb * (mx_b + std::log(std::max(sm_b, 1.0e-30F)));
                }

                // Systematic stratified resampling strictly over valid worlds (preserves Bug-2B
                // valid-world exclusion invariant with zero invalid-world resurrection!).
                const int K_resamp = std::clamp(cfg.num_worlds, 1, K);
                const int pool_n = static_cast<int>(pool_idx.size());
                std::mt19937_64 s_rng(cfg.rng_seed ^ 0xBADC0FFEE1234567ULL);
                std::uniform_real_distribution<double> u_dist(
                    0.0,
                    1.0 / static_cast<double>(K_resamp)
                );
                const double u0 = u_dist(s_rng);
                std::vector<int> resamp(static_cast<Sz>(K_resamp), pool_idx[0]);
                double cdf = pool_w[0];
                int cur_p = 0;
                for (int i = 0; i < K_resamp; ++i) {
                    const double target_u =
                        u0 + static_cast<double>(i) / static_cast<double>(K_resamp);
                    while (cur_p + 1 < pool_n && cdf < target_u) {
                        ++cur_p;
                        cdf += pool_w[static_cast<Sz>(cur_p)];
                    }
                    resamp[static_cast<Sz>(i)] = pool_idx[static_cast<Sz>(cur_p)];
                }
                K_eff = K_resamp;
                valid_worlds = std::move(resamp);
                ck(cudaMemcpyAsync(
                       d_world_perm_,
                       valid_worlds.data(),
                       static_cast<Sz>(K_eff) * sizeof(int),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "bayes perm h2d");
                d_valid_perm = d_world_perm_;
                bayes_reweighted = true;

                res.bayes_beta_star = h_bayes_meta2_pin_[0];
                res.bayes_ess_ratio = h_bayes_meta2_pin_[1];
                res.bayes_n_events = n_ev;
                res.bayes_ms = static_cast<float>(std::chrono::duration<double, std::milli>(
                                                      std::chrono::steady_clock::now() - t_b0
                )
                                                      .count());
            }
        }
    }

    // Bug 2B: Always-on valid-world compaction whenever 0 < riichi_invalid_worlds < K
    // (skipped when Bayesian systematic resampling already built posterior `d_world_perm_`).
    if (!bayes_reweighted && res.base.riichi_invalid_worlds > 0 &&
        res.base.riichi_invalid_worlds < K && base_.last_world_valid_dev() != nullptr) {
        ck(cudaMemcpyAsync(
               h_world_valid_pin_,
               base_.last_world_valid_dev(),
               static_cast<Sz>(K) * sizeof(std::uint8_t),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "r34 wvalid d2h");
        ck(cudaStreamSynchronize(stream), "r34 wvalid sync");
        std::vector<int> compact_w;
        compact_w.reserve(static_cast<Sz>(K));
        for (int k = 0; k < K; ++k) {
            if (h_world_valid_pin_[k] != 0U) {
                compact_w.push_back(k);
            }
        }
        if (!compact_w.empty() && static_cast<int>(compact_w.size()) < K) {
            K_eff = static_cast<int>(compact_w.size());
            valid_worlds = std::move(compact_w);
            ck(cudaMemcpyAsync(
                   d_world_perm_,
                   valid_worlds.data(),
                   static_cast<Sz>(K_eff) * sizeof(int),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "r34 wperm h2d");
            d_valid_perm = d_world_perm_;
        }
    }

    if (cfg.rung <= V72Rung::Rung2BNet) {
        apply_cert_bottom_mask(res);
        fill_override_diag(
            res,
            res.base.best_idx,
            worlds_valid_reported,
            K,
            0,
            cfg.tau,
            false,
            false,
            0.0F,
            0.0F
        );
        return res;
    }

    // 5. Rung-3: Unpack valid B-Net/B1 worlds -> GPU-tile root1 -> inject -> exact DealInTable34!
    v72_r3_unpack_bnet_worlds_kernel<<<static_cast<unsigned int>(K_eff), 128U, 0U, stream>>>(
        {base_.last_worlds_dev(),
         d_valid_perm,
         d_opp_hands_,
         d_opp_aka_,
         d_wall_bag_,
         d_wall_aka_,
         d_world_seeds_,
         K_eff,
         cfg.rng_seed ^ 0x517CC1B727220A95ULL}
    );
    batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, K_eff, stream);
    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_opp_hands_;
    iv.opp_aka_3x3 = d_opp_aka_;
    iv.wall_bag_34 = d_wall_bag_;
    iv.wall_aka_3 = d_wall_aka_;
    iv.world_seeds = d_world_seeds_;
    iv.hero_seat = hero_seat_i;
    iv.num_worlds = K_eff;
    batch_worlds_->inject_belief_worlds_async(iv, stream);
    mahcu::OorasuDealInSpec oo_spec{};
    oo_spec.enabled = is_oorasu;
    for (int r = 0; r < 4; ++r) {
        oo_spec.payoff[r] = payoff_vec.u[r];
    }
    batch_worlds_
        ->compute_analytical_dealin_table_async(hero_seat_i, K_eff, d_dealin34_, stream, &oo_spec);

    std::memcpy(stg.q_in, res.base.q_bar, static_cast<Sz>(A) * 4U);
    std::memcpy(stg.actor_in, res.base.actor_logits, static_cast<Sz>(A) * 4U);
    ck(cudaMemcpyAsync(
           d_oorasu_,
           &stg.oorasu,
           sizeof(V72OorasuState),
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 oo");
    ck(cudaMemcpyAsync(
           d_r3_q_in_,
           stg.q_in,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 qin");
    ck(cudaMemcpyAsync(
           d_r3_actor_in_,
           stg.actor_in,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r34 ain");
    v72_r3_apply_dealin_and_oorasu_kernel<<<1U, 128U, 0U, stream>>>(
        {d_oorasu_,
         d_dealin34_,
         d_r3_q_in_,
         d_r3_actor_in_,
         d_eq_root_opt,
         d_root_desc_c_,
         d_r3_q_out_,
         d_r3_sigma_out_,
         d_r3_meta_out_,
         payoff_vec,
         A,
         cfg.dealin_blend,
         cfg.tau,
         cfg.beta,
         cfg.oorasu_tau,
         cfg.enable_agari_certified}
    );
    ck(cudaMemcpyAsync(
           &stg.dealin34,
           d_dealin34_,
           sizeof(mahcu::DealInTable34),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 di d2h");
    ck(cudaMemcpyAsync(
           stg.q_out,
           d_r3_q_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 q3 d2h");
    ck(cudaMemcpyAsync(
           stg.sigma_out,
           d_r3_sigma_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r34 s3 d2h");
    ck(cudaMemcpyAsync(stg.meta4, d_r3_meta_out_, 16U, cudaMemcpyDeviceToHost, stream),
       "r34 m3 d2h");
    ck(cudaStreamSynchronize(stream), "r34 r3 sync");

    res.dealin34 = stg.dealin34;
    for (int i = 0; i < A; ++i) {
        res.q_r3[i] = stg.q_out[i];
        res.base.q_bar[i] = stg.q_out[i];
        res.base.sigma_star[i] = stg.sigma_out[i];
    }
    res.base.best_idx = static_cast<int>(stg.meta4[0] + 0.5F);
    res.base.best_mahcu_action = static_cast<int>(stg.meta4[1] + 0.5F);
    res.base.v_god = stg.meta4[2];
    if (cert_bottom_idx >= 0) {
        res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
    }

    const float eff_tau = (is_oorasu && cfg.oorasu_tau >= 0.0F) ? cfg.oorasu_tau : cfg.tau;
    const V72ModelParams* rollout_model =
        (fast_opt != nullptr) ? fast_opt : (cfg.ataraxos_core ? &actor : nullptr);
    if (cfg.rung == V72Rung::Rung3DealInOorasu || rollout_model == nullptr ||
        cfg.rollout_depth <= 0) {
        apply_cert_bottom_mask(res);
        fill_override_diag(
            res,
            res.base.best_idx,
            worlds_valid_reported,
            K,
            0,
            eff_tau,
            true,
            false,
            0.0F,
            0.0F
        );
        return res;
    }
    if (cfg.ataraxos_core) {
        const auto& rc = rollout_model->cfg;
        if (rc.width != fast_cfg_.width || rc.depth != fast_cfg_.depth ||
            rc.heads != fast_cfg_.heads || rc.head_dim != fast_cfg_.head_dim ||
            rc.swiglu_ff != fast_cfg_.swiglu_ff ||
            rc.enable_attn_res != fast_cfg_.enable_attn_res ||
            rc.enable_event_gru != fast_cfg_.enable_event_gru ||
            rc.enable_graph_bias != fast_cfg_.enable_graph_bias ||
            rc.enable_smolgen != fast_cfg_.enable_smolgen ||
            rc.rec_core_start != fast_cfg_.rec_core_start ||
            rc.rec_core_len != fast_cfg_.rec_core_len || rc.rec_loops != fast_cfg_.rec_loops) {
            throw std::invalid_argument(
                "V72SearchR34Engine::search_state: rollout_model->cfg does not match fast_cfg_"
            );
        }
    }

    // 6. Rung-4: Depth-Sweep Paired-CRN Rollouts (Clean Ataraxos-Core flat wave OR Sequential
    //    Gumbel Halving) + 4-Seat PrivQCritic Leaf + Optional Kyoku-End Latch + Control Variate!
    const float eff_beta = (is_oorasu && cfg.oorasu_tau == 0.0F) ? 0.0F : std::max(0.0F, cfg.beta);
    const float eff_tb = eff_tau + eff_beta;
    const bool use_tau = (eff_tb > 1.0e-5F);
    const float w_pi_r4 = use_tau ? (eff_tau / eff_tb) : 0.0F;
    const float w_eq_r4 = use_tau ? (eff_beta / eff_tb) : 0.0F;
    const float inv_eff_tau = use_tau ? (1.0F / eff_tb) : 0.0F;

    // Normalize actor log-prior & optional eq anchor once so shortlist, halving, paired-z, and
    // final selection share the exact same Dual-KL God-Equation objective.
    int prior_best = (cert_bottom_idx == 0 && A >= 2) ? 1 : 0;
    float mp = res.base.actor_logits[0];
    float best_unmasked_l = -1.0e30F;
    float me =
        (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[0] : res.base.actor_logits[0];
    for (int i = 0; i < A; ++i) {
        mp = std::max(mp, res.base.actor_logits[i]);
        const float ev_l = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                               : res.base.actor_logits[i];
        me = std::max(me, ev_l);
        if (i != cert_bottom_idx && res.base.actor_logits[i] > best_unmasked_l) {
            best_unmasked_l = res.base.actor_logits[i];
            prior_best = i;
        }
    }
    float sp = 0.0F;
    float se_eq = 0.0F;
    for (int i = 0; i < A; ++i) {
        sp += std::exp(res.base.actor_logits[i] - mp);
        const float ev_l = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                               : res.base.actor_logits[i];
        se_eq += std::exp(ev_l - me);
    }
    const float lzp = mp + std::log(std::max(sp, 1.0e-30F));
    const float lze = me + std::log(std::max(se_eq, 1.0e-30F));
    std::vector<float> log_pi(static_cast<Sz>(A), 0.0F);
    for (int i = 0; i < A; ++i) {
        const float lp = res.base.actor_logits[i] - lzp;
        const float le = ((cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                              : res.base.actor_logits[i]) -
            lze;
        log_pi[static_cast<Sz>(i)] = use_tau ? (w_pi_r4 * lp + w_eq_r4 * le) : lp;
    }

    // Pull cheap 1-ply Q_priv(w_k, a) [K, A] for Sec 10 unbiased control variate (valid worlds only)!
    const bool use_cv =
        cfg.use_control_variate && (base_.last_q_kxa_dev() != nullptr) && (K_eff >= 2);
    std::vector<double> q_cheap_mean(static_cast<Sz>(A), 0.0);
    if (use_cv) {
        if (!q_kxa_downloaded) {
            ck(cudaMemcpyAsync(
                   h_q_kxa_pin_,
                   base_.last_q_kxa_dev(),
                   static_cast<Sz>(K) * static_cast<Sz>(A) * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 qkxa d2h");
            ck(cudaStreamSynchronize(stream), "r4 qkxa sync");
            q_kxa_downloaded = true;
        }
        for (int a = 0; a < A; ++a) {
            double acc = 0.0;
            for (int j = 0; j < K_eff; ++j) {
                const int orig_w = valid_worlds[static_cast<Sz>(j)];
                acc += static_cast<double>(
                    h_q_kxa_pin_[static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a)]
                );
            }
            q_cheap_mean[static_cast<Sz>(a)] = acc / static_cast<double>(K_eff);
        }
    }

    // Select shortlist of M_0 surviving actions (excluding certified-4th-place Tsumo if active!).
    std::vector<int> surv;
    surv.reserve(static_cast<Sz>(A));
    for (int i = 0; i < A; ++i) {
        if (i != cert_bottom_idx) {
            surv.push_back(i);
        }
    }
    if (surv.empty()) {
        surv.push_back(0);
    }
    std::vector<double> rank_score(static_cast<Sz>(A), 0.0);
    if (cfg.ataraxos_core) {
        for (int i : surv) {
            const float q_rank = is_oorasu ? res.q_r3[i] : stg.q_in[i];
            rank_score[static_cast<Sz>(i)] = use_tau
                ? static_cast<double>(log_pi[static_cast<Sz>(i)] + q_rank * inv_eff_tau)
                : static_cast<double>(q_rank);
        }
        std::sort(surv.begin(), surv.end(), [&](int x, int y) {
            const double sx = rank_score[static_cast<Sz>(x)];
            const double sy = rank_score[static_cast<Sz>(y)];
            if (sx != sy) {
                return sx > sy;
            }
            if (log_pi[static_cast<Sz>(x)] != log_pi[static_cast<Sz>(y)]) {
                return log_pi[static_cast<Sz>(x)] > log_pi[static_cast<Sz>(y)];
            }
            return x < y;
        });
    } else {
        std::mt19937_64 g_rng(cfg.rng_seed ^ 0xA24BAED4963EE407ULL);
        std::uniform_real_distribution<double> u01(1.0e-7, 1.0 - 1.0e-7);
        for (int i : surv) {
            const double gumbel = -std::log(-std::log(u01(g_rng)));
            const double base_sc = use_tau
                ? static_cast<double>(log_pi[static_cast<Sz>(i)] + res.q_r3[i] * inv_eff_tau)
                : static_cast<double>(res.q_r3[i]);
            rank_score[static_cast<Sz>(i)] = base_sc + 0.05 * gumbel;
        }
        std::sort(surv.begin(), surv.end(), [&](int x, int y) {
            return rank_score[static_cast<Sz>(x)] > rank_score[static_cast<Sz>(y)];
        });
    }
    const int avail_a = static_cast<int>(surv.size());
    const int m0 = std::min<int>({avail_a, std::max(2, cfg.init_shortlist), 16, max_roll_lanes_});
    surv.resize(static_cast<Sz>(m0));
    std::vector<int> must_keep = {prior_best};
    if (cfg.ataraxos_core && is_oorasu) {
        for (int i = 0; i < A; ++i) {
            if (i == cert_bottom_idx) {
                continue;
            }
            const int ma = cand_mahcu_all[i];
            if ((ma == mahcu::kActionRon || ma == mahcu::kActionTsumo ||
                 ma == mahcu::kActionPass) &&
                std::find(must_keep.begin(), must_keep.end(), i) == must_keep.end()) {
                must_keep.push_back(i);
            }
        }
    }
    for (int req_idx : must_keep) {
        if (std::find(surv.begin(), surv.end(), req_idx) != surv.end()) {
            continue;
        }
        for (int pos = m0 - 1; pos >= 0; --pos) {
            if (std::find(must_keep.begin(), must_keep.end(), surv[static_cast<Sz>(pos)]) ==
                must_keep.end()) {
                surv[static_cast<Sz>(pos)] = req_idx;
                break;
            }
        }
    }

    for (int i = 0; i < A; ++i) {
        res.q_r4[i] = res.q_r3[i];
    }
    const int D = std::max(1, cfg.rollout_depth);
    const float inv_ft = (cfg.fast_rollout_temp > 1.0e-4F) ? (1.0F / cfg.fast_rollout_temp) : 0.0F;

    // Precompute world permutation over valid worlds [0..K_eff-1].
    // Optional Two-Phase Stratified Lethal-Tail Screening (Frontier Theorem F6) reuses
    // preallocated `d_world_perm_` (zero per-move cudaMalloc/cudaFree!).
    const bool use_strat = (cfg.screen_worlds > 0) && use_cv && (K_eff >= 8);
    std::vector<int> strat_of(static_cast<Sz>(K_eff), 0);
    std::vector<int> world_perm_compact(static_cast<Sz>(K_eff));
    std::iota(world_perm_compact.begin(), world_perm_compact.end(), 0);
    std::vector<int> world_perm_orig = valid_worlds;
    int strat_n1 = 0;
    if (use_strat) {
        std::vector<std::pair<double, int>> swing(static_cast<Sz>(K_eff));
        for (int j = 0; j < K_eff; ++j) {
            const int orig_w = valid_worlds[static_cast<Sz>(j)];
            const double c_pri = static_cast<double>(
                h_q_kxa_pin_
                    [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(prior_best)]
            );
            double mx_d = 0.0;
            for (int idx : surv) {
                const double c_a = static_cast<double>(
                    h_q_kxa_pin_
                        [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(idx)]
                );
                mx_d = std::max(mx_d, std::fabs(c_a - c_pri));
            }
            swing[static_cast<Sz>(j)] = {mx_d, j};
        }
        std::sort(swing.begin(), swing.end(), [](const auto& x, const auto& y) {
            return x.first > y.first;
        });
        strat_n1 = std::clamp(K_eff / 4, 2, K_eff - 2);
        auto stratum_std = [&](int beg, int end) -> double {
            const int cnt = std::max(1, end - beg);
            double mu = 0.0;
            for (int i = beg; i < end; ++i) {
                mu += swing[static_cast<Sz>(i)].first;
            }
            mu /= static_cast<double>(cnt);
            double ss = 0.0;
            for (int i = beg; i < end; ++i) {
                const double d = swing[static_cast<Sz>(i)].first - mu;
                ss += d * d;
            }
            return std::sqrt(ss / static_cast<double>(std::max(1, cnt - 1))) + 1.0e-4;
        };
        const double s1 = stratum_std(0, strat_n1);
        const double s0 = stratum_std(strat_n1, K_eff);
        const double w1 = static_cast<double>(strat_n1) * s1;
        const double w0 = static_cast<double>(K_eff - strat_n1) * s0;
        const double frac1 = w1 / std::max(w1 + w0, 1.0e-12);
        for (int i = 0; i < K_eff; ++i) {
            strat_of[static_cast<Sz>(swing[static_cast<Sz>(i)].second)] = (i < strat_n1) ? 1 : 0;
        }
        std::mt19937_64 strat_rng(cfg.rng_seed ^ 0x94D049BB133111EBULL);
        std::shuffle(
            swing.begin(),
            swing.begin() + static_cast<std::ptrdiff_t>(strat_n1),
            strat_rng
        );
        std::shuffle(swing.begin() + static_cast<std::ptrdiff_t>(strat_n1), swing.end(), strat_rng);
        int p1 = 0;
        int p0 = strat_n1;
        double acc_target = 0.0;
        int taken1 = 0;
        for (int i = 0; i < K_eff; ++i) {
            acc_target += frac1;
            const bool want1 =
                (p1 < strat_n1) && ((p0 >= K_eff) || (static_cast<double>(taken1) < acc_target));
            const int cj =
                want1 ? swing[static_cast<Sz>(p1++)].second : swing[static_cast<Sz>(p0++)].second;
            if (want1) {
                ++taken1;
            }
            world_perm_compact[static_cast<Sz>(i)] = cj;
            world_perm_orig[static_cast<Sz>(i)] = valid_worlds[static_cast<Sz>(cj)];
        }
        ck(cudaMemcpyAsync(
               d_world_perm_,
               world_perm_orig.data(),
               static_cast<Sz>(K_eff) * sizeof(int),
               cudaMemcpyHostToDevice,
               stream
           ),
           "r4 perm h2d");
        v72_r3_unpack_bnet_worlds_kernel<<<static_cast<unsigned int>(K_eff), 128U, 0U, stream>>>(
            {base_.last_worlds_dev(),
             d_world_perm_,
             d_opp_hands_,
             d_opp_aka_,
             d_wall_bag_,
             d_wall_aka_,
             d_world_seeds_,
             K_eff,
             cfg.rng_seed ^ 0x517CC1B727220A95ULL}
        );
        batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, K_eff, stream);
        batch_worlds_->inject_belief_worlds_async(iv, stream);
        ck(cudaStreamSynchronize(stream), "r4 perm sync");
        res.stratified_used = true;
    }

    const bool use_kyoku_latch = cfg.rollout_to_kyoku_end;
    const int root_round_i = static_cast<int>(stg.oorasu.round_num);
    const int root_honba_i = static_cast<int>(stg.oorasu.honba);

    auto run_rollout_wave = [&](const std::vector<int>& cand_list,
                                int w_off,
                                int kr,
                                int policy_tilt,
                                const int* wave_world_orig) {
        const int m_cnt = static_cast<int>(cand_list.size());
        const int lanes = m_cnt * kr;
        const U32 cap_cands_wave = static_cast<U32>(lanes) * static_cast<U32>(mahcu::kMaxActions);
        // Bug 3B: forward per-world seeds so all actions m=0..M-1 for world k draw identical
        // next-kyoku walls under `crn_round_wall_key = true`.
        batch_roll_->tile_worlds_slice_from_async(
            *batch_worlds_,
            w_off,
            kr,
            m_cnt,
            stream,
            d_world_seeds_
        );
        if (wave_world_orig != nullptr) {
            ck(cudaMemcpyAsync(
                   d_roll_world_orig_,
                   wave_world_orig,
                   static_cast<Sz>(kr) * sizeof(int),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "r4 worig h2d");
        }
        for (int m = 0; m < m_cnt; ++m) {
            stg.cands[m] = static_cast<std::int32_t>(cand_mahcu_all[cand_list[static_cast<Sz>(m)]]);
        }
        ck(cudaMemcpyAsync(
               d_cand_mahcu_,
               stg.cands,
               static_cast<Sz>(m_cnt) * 4U,
               cudaMemcpyHostToDevice,
               stream
           ),
           "r4 cands");
        v72_r4_fill_root_actions_kernel<<<
            static_cast<unsigned int>((lanes + 255) / 256),
            256U,
            0U,
            stream>>>(d_cand_mahcu_, d_roll_acts_, m_cnt, kr);
        if (use_kyoku_latch) {
            ck(cudaMemsetAsync(d_lane_latched_, 0, static_cast<Sz>(lanes), stream), "r4 zlat");
            ck(cudaMemsetAsync(d_latch_cnt_, 0, 2U * sizeof(U32), stream), "r4 zlcnt");
        }
        batch_roll_->step_cohort_async(d_roll_acts_, stream, true);
        ++res.total_rollout_plies;

        const bool need_roll_ev = rollout_model->cfg.enable_event_gru ||
            (use_kyoku_latch && privq_opt->cfg.enable_event_gru);
        U32 latched_so_far = 0U;
        U32 max_latched_ev = 0U;

        for (int ply = 1; ply < D; ++ply) {
            mahcu::PacketV72DenseViews rpv{};
            rpv.tok_v71_bf16 = d_roll_tok71_;
            rpv.desc_i8 = d_roll_desc_d_;
            rpv.tok_v72_pub_bf16 = d_roll_tok72_;
            rpv.tok_v72_priv_bf16 = use_kyoku_latch ? d_roll_priv_ : nullptr;
            rpv.events_u32 = need_roll_ev ? d_roll_ev_ : nullptr;
            rpv.event_lens = need_roll_ev ? d_roll_evl_ : nullptr;
            batch_roll_->encode_packet_v72_dense_async(rpv, stream);
            batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
            v72_r4_extract_roll_done_kernel<<<
                static_cast<unsigned int>((lanes + 255) / 256),
                256U,
                0U,
                stream>>>(d_roll_meta_, d_roll_done_, lanes);
            if (use_kyoku_latch) {
                v72_r4_latch_kyoku_end_kernel<<<
                    static_cast<unsigned int>((lanes + 3) / 4),
                    128U,
                    0U,
                    stream>>>(
                    {d_roll_priv_,
                     d_roll_meta_,
                     privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr,
                     privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                     d_latched_priv_,
                     d_latched_meta_,
                     privq_opt->cfg.enable_event_gru ? d_latched_ev_ : nullptr,
                     privq_opt->cfg.enable_event_gru ? d_latched_evl_ : nullptr,
                     d_lane_latched_,
                     d_latch_cnt_,
                     lanes,
                     root_round_i,
                     root_honba_i,
                     0}
                );
                ck(cudaMemcpyAsync(
                       h_latch_cnt_pin_,
                       d_latch_cnt_,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "r4 lcnt");
            }
            ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "r4 ztc");
            v72_r4_compact_desc_kernel<<<
                static_cast<unsigned int>((lanes + 3) / 4),
                128U,
                0U,
                stream>>>(
                {d_roll_desc_d_,
                 rollout_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                 use_kyoku_latch ? d_lane_latched_ : nullptr,
                 d_roll_done_,
                 d_roll_desc_c_,
                 d_roll_offs_,
                 d_roll_lc_,
                 d_roll_tc2_,
                 lanes,
                 cap_cands_wave}
            );
            ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream),
               "r4 tc");
            ck(cudaStreamSynchronize(stream), "r4 tc sync");
            if (use_kyoku_latch) {
                latched_so_far = h_latch_cnt_pin_[0];
                max_latched_ev = h_latch_cnt_pin_[1];
                if (latched_so_far >= static_cast<U32>(lanes)) {
                    break;
                }
            }
            const int tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], cap_cands_wave));
            if (tc <= 0) {
                break;
            }
            const int max_ev = std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
            V72ForwardInput fin_f{};
            fin_f.batch = lanes;
            fin_f.total_cands = tc;
            fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
            fin_f.desc_i8 = d_roll_desc_c_;
            fin_f.offsets = d_roll_offs_;
            fin_f.legal_count = d_roll_lc_;
            fin_f.events_u32 =
                (rollout_model->cfg.enable_event_gru && max_ev > 0) ? d_roll_ev_ : nullptr;
            fin_f.event_lens =
                (rollout_model->cfg.enable_event_gru && max_ev > 0) ? d_roll_evl_ : nullptr;
            fin_f.event_seq_len = (rollout_model->cfg.enable_event_gru && max_ev > 0) ? max_ev : 0;
            fin_f.event_stride =
                (rollout_model->cfg.enable_event_gru && max_ev > 0) ? kV72MaxEvents : 0;
            fin_f.skip_value_head = true;
            fin_f.skip_belief_heads = true;
            V72ForwardOutput fout_f{};
            v72_model_forward(*rollout_model, ws_fast_, fin_f, fout_f, false, stream);
            v72_r4_pick_actions_kernel<<<
                static_cast<unsigned int>((lanes + 255) / 256),
                256U,
                0U,
                stream>>>(
                {fout_f.action_logits,
                 d_roll_desc_c_,
                 d_roll_offs_,
                 d_roll_lc_,
                 d_roll_acts_,
                 d_roll_meta_,
                 (wave_world_orig != nullptr) ? d_roll_world_orig_ : nullptr,
                 lanes,
                 kr,
                 ply,
                 inv_ft,
                 cfg.rng_seed,
                 policy_tilt,
                 hero_seat_i}
            );
            batch_roll_->step_cohort_async(d_roll_acts_, stream, true);
            ++res.total_rollout_plies;
        }

        const std::uint16_t* leaf_priv_ptr = d_roll_priv_;
        const mahcu::LaneRolloutMeta* leaf_meta_ptr = d_roll_meta_;
        const U32* leaf_ev_ptr = d_roll_ev_;
        const std::int32_t* leaf_evl_ptr = d_roll_evl_;
        int leaf_max_ev = std::min<int>(kV72MaxEvents, root_ev_len + 2 * D + 4);

        if (use_kyoku_latch) {
            if (latched_so_far < static_cast<U32>(lanes)) {
                batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
                mahcu::PacketV72DenseViews lpv{};
                lpv.tok_v71_bf16 = d_roll_tok71_;
                lpv.desc_i8 = d_roll_desc_d_;
                lpv.tok_v72_pub_bf16 = d_roll_tok72_;
                lpv.tok_v72_priv_bf16 = d_roll_priv_;
                lpv.events_u32 = privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
                lpv.event_lens = privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
                batch_roll_->encode_packet_v72_dense_async(lpv, stream);
                v72_r4_latch_kyoku_end_kernel<<<
                    static_cast<unsigned int>((lanes + 3) / 4),
                    128U,
                    0U,
                    stream>>>(
                    {d_roll_priv_,
                     d_roll_meta_,
                     privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr,
                     privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                     d_latched_priv_,
                     d_latched_meta_,
                     privq_opt->cfg.enable_event_gru ? d_latched_ev_ : nullptr,
                     privq_opt->cfg.enable_event_gru ? d_latched_evl_ : nullptr,
                     d_lane_latched_,
                     d_latch_cnt_,
                     lanes,
                     root_round_i,
                     root_honba_i,
                     1}
                );
                ck(cudaMemcpyAsync(
                       h_latch_cnt_pin_,
                       d_latch_cnt_,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "r4 lcnt final");
                ck(cudaStreamSynchronize(stream), "r4 lcnt sync");
                max_latched_ev = h_latch_cnt_pin_[1];
            }
            leaf_priv_ptr = d_latched_priv_;
            leaf_meta_ptr = d_latched_meta_;
            leaf_ev_ptr = d_latched_ev_;
            leaf_evl_ptr = d_latched_evl_;
            leaf_max_ev = std::min<int>(kV72MaxEvents, static_cast<int>(max_latched_ev));
        } else {
            batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
            mahcu::PacketV72DenseViews lpv{};
            lpv.tok_v71_bf16 = d_roll_tok71_;
            lpv.desc_i8 = d_roll_desc_d_;
            lpv.tok_v72_pub_bf16 = d_roll_tok72_;
            lpv.tok_v72_priv_bf16 = d_roll_priv_;
            lpv.events_u32 = privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
            lpv.event_lens = privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
            batch_roll_->encode_packet_v72_dense_async(lpv, stream);
        }

        V72ForwardInput fin_l{};
        fin_l.batch = lanes;
        fin_l.total_cands = 0;
        fin_l.tokens_bf16 = reinterpret_cast<const Bf16*>(leaf_priv_ptr);
        fin_l.events_u32 =
            (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_ev_ptr : nullptr;
        fin_l.event_lens =
            (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_evl_ptr : nullptr;
        fin_l.event_seq_len =
            (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_max_ev : 0;
        fin_l.event_stride =
            (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? kV72MaxEvents : 0;
        fin_l.q_payoff = payoff_vec;
        V72ForwardOutput fout_l{};
        v72_model_forward(*privq_opt, ws_leaf_q_, fin_l, fout_l, false, stream);

        v72_r4_eval_leaf_utility_kernel<<<
            static_cast<unsigned int>((lanes + 255) / 256),
            256U,
            0U,
            stream>>>(
            {leaf_meta_ptr, fout_l.rank4_logits, d_leaf_util_, payoff_vec, lanes, hero_seat_i}
        );
        ck(cudaMemcpyAsync(
               h_leaf_util_pin_,
               d_leaf_util_,
               static_cast<Sz>(lanes) * 4U,
               cudaMemcpyDeviceToHost,
               stream
           ),
           "r4 leaf d2h");
        ck(cudaStreamSynchronize(stream), "r4 leaf sync");
    };

    const bool flat_single_wave = cfg.ataraxos_core && (m0 * K_eff <= max_roll_lanes_);
    const float eff_sparta_z = cfg.ataraxos_core ? 0.0F : cfg.sparta_z;
    int total_rounds_est = 1;
    if (!flat_single_wave) {
        for (int tmp_m = m0; tmp_m > 2; tmp_m = std::max(2, tmp_m / 2)) {
            ++total_rounds_est;
        }
    }
    int world_cursor = 0;
    int round_idx = 0;
    double last_prior_se = 0.0;
    float last_prior_z_raw = 0.0F;
    while (surv.size() >= 2U) {
        const int M = static_cast<int>(surv.size());
        const int rounds_left = std::max(1, total_rounds_est - round_idx);
        const int cap_k = std::max(1, max_roll_lanes_ / M);
        int world_offset = 0;
        int Kr = 1;
        if (world_cursor < K_eff) {
            const int rem_k = K_eff - world_cursor;
            const int slice_target = (rounds_left > 1) ? std::max(1, rem_k / rounds_left) : rem_k;
            Kr = std::max(1, std::min({cap_k, rem_k, slice_target}));
            world_offset = world_cursor;
            world_cursor += Kr;
        } else {
            Kr = std::max(1, std::min(K_eff, cap_k));
            world_offset = 0;
        }

        // Optional Executable Continuation Policy Portfolio on final top-2 round (Frontier §2.3)
        const int n_pol = (cfg.enable_policy_portfolio && M == 2) ? 3 : 1;
        std::vector<double> world_u(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
        std::vector<double> world_g(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
        std::vector<int> s_idx_round(static_cast<Sz>(Kr), 0);
        std::vector<int> orig_wk_round(static_cast<Sz>(Kr), 0);
        for (int k = 0; k < Kr; ++k) {
            s_idx_round[static_cast<Sz>(k)] = world_perm_compact[static_cast<Sz>(world_offset + k)];
            orig_wk_round[static_cast<Sz>(k)] = world_perm_orig[static_cast<Sz>(world_offset + k)];
        }
        double best_pol_ev = -1.0e30;
        int best_pol = 0;
        for (int pol = 0; pol < n_pol; ++pol) {
            run_rollout_wave(surv, world_offset, Kr, pol, orig_wk_round.data());
            std::vector<double> pol_world_u(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
            std::vector<double> pol_world_g(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
            std::vector<double> pol_q(static_cast<Sz>(M), 0.0);
            for (int m = 0; m < M; ++m) {
                const int orig_idx = surv[static_cast<Sz>(m)];
                std::vector<double> g_vec(static_cast<Sz>(Kr), 0.0);
                double s = 0.0;
                for (int k = 0; k < Kr; ++k) {
                    const int orig_wk = orig_wk_round[static_cast<Sz>(k)];
                    double u_k = static_cast<double>(h_leaf_util_pin_[m * Kr + k]);
                    g_vec[static_cast<Sz>(k)] = u_k;
                    pol_world_g[static_cast<Sz>(m) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] =
                        u_k;
                    if (use_cv) {
                        const double q_wk =
                            static_cast<double>(h_q_kxa_pin_
                                                    [static_cast<Sz>(orig_wk) * static_cast<Sz>(A) +
                                                     static_cast<Sz>(orig_idx)]);
                        u_k = q_cheap_mean[static_cast<Sz>(orig_idx)] + (u_k - q_wk);
                    }
                    // Bug 3A: under Ataraxos-Core, use exact per-world rollout u_k directly in
                    // Oorasu instead of smearing 50/50 with Rung-3 q_r3.
                    if (is_oorasu && !cfg.ataraxos_core) {
                        u_k = 0.5 * u_k + 0.5 * static_cast<double>(res.q_r3[orig_idx]);
                    }
                    pol_world_u[static_cast<Sz>(m) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] =
                        u_k;
                    s += u_k;
                }
                if (use_strat) {
                    std::vector<double> c_all(static_cast<Sz>(K_eff), 0.0);
                    for (int j = 0; j < K_eff; ++j) {
                        const int orig_w = valid_worlds[static_cast<Sz>(j)];
                        c_all[static_cast<Sz>(j)] =
                            static_cast<double>(h_q_kxa_pin_
                                                    [static_cast<Sz>(orig_w) * static_cast<Sz>(A) +
                                                     static_cast<Sz>(orig_idx)]);
                    }
                    double est = v72_stratified_residual_mean(
                        c_all.data(),
                        K_eff,
                        strat_of.data(),
                        2,
                        s_idx_round.data(),
                        g_vec.data(),
                        Kr
                    );
                    if (is_oorasu && !cfg.ataraxos_core) {
                        est = 0.5 * est + 0.5 * static_cast<double>(res.q_r3[orig_idx]);
                    }
                    pol_q[static_cast<Sz>(m)] = est;
                } else {
                    pol_q[static_cast<Sz>(m)] = s / static_cast<double>(Kr);
                }
            }
            const double mx_ev = *std::max_element(pol_q.begin(), pol_q.end());
            if (pol == 0 || mx_ev > best_pol_ev) {
                best_pol_ev = mx_ev;
                best_pol = pol;
                world_u = std::move(pol_world_u);
                world_g = std::move(pol_world_g);
                for (int m = 0; m < M; ++m) {
                    res.q_r4[surv[static_cast<Sz>(m)]] =
                        static_cast<float>(pol_q[static_cast<Sz>(m)]);
                }
            }
        }
        res.best_continuation_policy = best_pol;

        auto god_score_of = [&](int idx) -> double {
            return use_tau ? (static_cast<double>(log_pi[static_cast<Sz>(idx)]) +
                              static_cast<double>(res.q_r4[idx]) * static_cast<double>(inv_eff_tau))
                           : static_cast<double>(res.q_r4[idx]);
        };

        std::vector<int> order(static_cast<Sz>(M));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            return god_score_of(surv[static_cast<Sz>(x)]) > god_score_of(surv[static_cast<Sz>(y)]);
        });

        // Signed Paired-CRN Welch z (or matching Stratified Residual z when use_strat is active)
        // on both raw Q difference and the God-Equation objective difference:
        //   d = eff_tau * (log_pi[a1] - log_pi[a2]) + (Q_hat(a1) - Q_hat(a2))
        // NEVER uses std::fabs(md): negative md MUST NOT trigger early stopping or SPARTA pass!
        auto paired_stats = [&](int m1,
                                int m2,
                                double& se_out,
                                float& z_raw_out,
                                float& z_god_out) {
            se_out = 0.0;
            z_raw_out = 0.0F;
            z_god_out = 0.0F;
            if (Kr < 2 || m1 == m2) {
                return;
            }
            const int a1 = surv[static_cast<Sz>(m1)];
            const int a2 = surv[static_cast<Sz>(m2)];
            const double prior_delta = use_tau
                ? (static_cast<double>(eff_tb) *
                   (static_cast<double>(log_pi[static_cast<Sz>(a1)]) -
                    static_cast<double>(log_pi[static_cast<Sz>(a2)])))
                : 0.0;
            auto ratio_clamp = [](double num, double se) -> float {
                if (se > 1.0e-7) {
                    return std::clamp(static_cast<float>(num / se), -20.0F, 20.0F);
                }
                return (num > 1.0e-7) ? 20.0F : ((num < -1.0e-7) ? -20.0F : 0.0F);
            };
            if (use_strat) {
                const double q_diff =
                    static_cast<double>(res.q_r4[a1]) - static_cast<double>(res.q_r4[a2]);
                const double md = prior_delta + q_diff;
                std::vector<double> c_diff_all(static_cast<Sz>(K_eff), 0.0);
                for (int j = 0; j < K_eff; ++j) {
                    const int orig_w = valid_worlds[static_cast<Sz>(j)];
                    c_diff_all[static_cast<Sz>(j)] =
                        static_cast<double>(
                            h_q_kxa_pin_
                                [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a1)]
                        ) -
                        static_cast<double>(
                            h_q_kxa_pin_
                                [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a2)]
                        );
                }
                std::vector<double> g_diff_s(static_cast<Sz>(Kr), 0.0);
                for (int k = 0; k < Kr; ++k) {
                    g_diff_s[static_cast<Sz>(k)] =
                        world_g[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                        world_g[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)];
                }
                se_out = ((is_oorasu && !cfg.ataraxos_core) ? 0.5 : 1.0) *
                    v72_stratified_paired_se(
                             c_diff_all.data(),
                             K_eff,
                             strat_of.data(),
                             2,
                             s_idx_round.data(),
                             g_diff_s.data(),
                             Kr
                    );
                z_raw_out = ratio_clamp(q_diff, se_out);
                z_god_out = ratio_clamp(md, se_out);
                return;
            }
            double md_raw = 0.0;
            for (int k = 0; k < Kr; ++k) {
                md_raw +=
                    (world_u[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                     world_u[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)]);
            }
            md_raw /= static_cast<double>(Kr);
            double var = 0.0;
            for (int k = 0; k < Kr; ++k) {
                const double d =
                    (world_u[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                     world_u[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)]) -
                    md_raw;
                var += d * d;
            }
            se_out = std::sqrt(var / (static_cast<double>(Kr) * static_cast<double>(Kr - 1)));
            z_raw_out = ratio_clamp(md_raw, se_out);
            z_god_out = ratio_clamp(prior_delta + md_raw, se_out);
        };

        double se_top2 = 0.0;
        float z_raw_top2 = 0.0F;
        float z_pair = 0.0F;
        if (M >= 2) {
            paired_stats(order[0], order[1], se_top2, z_raw_top2, z_pair);
        }
        res.sparta_z_top2 = z_pair;

        // Track exact signed z(rank-1, prior_best) whenever prior_best is in the active set!
        int prior_m = -1;
        for (int m = 0; m < M; ++m) {
            if (surv[static_cast<Sz>(m)] == prior_best) {
                prior_m = m;
                break;
            }
        }
        if (prior_m >= 0) {
            // Strictly measure challenger evidence against prior_best; report 0 when prior wins
            // so confident agreements never inflate override z diagnostics (use sparta_z_top2).
            if (order[0] == prior_m) {
                last_prior_se = 0.0;
                last_prior_z_raw = 0.0F;
                res.sparta_z_vs_prior = 0.0F;
            } else {
                paired_stats(
                    order[0],
                    prior_m,
                    last_prior_se,
                    last_prior_z_raw,
                    res.sparta_z_vs_prior
                );
            }
        }

        ++round_idx;
        res.rounds_run = round_idx;

        // Bonferroni / multiple-testing adjustment across halving checks (M > 2)
        const float stop_z =
            eff_sparta_z * std::sqrt(1.0F + 0.25F * static_cast<float>(std::max(0, round_idx - 1)));
        if (flat_single_wave || M <= 2 || (eff_sparta_z > 0.0F && z_pair >= stop_z)) {
            break;
        }
        const int next_m = std::max(2, M / 2);
        std::vector<int> next_surv;
        next_surv.reserve(static_cast<Sz>(next_m));
        for (int i = 0; i < next_m; ++i) {
            next_surv.push_back(surv[static_cast<Sz>(order[static_cast<Sz>(i)])]);
        }
        if (cfg.use_sparta_guard &&
            std::find(next_surv.begin(), next_surv.end(), prior_best) == next_surv.end()) {
            next_surv.back() = prior_best;
        }
        surv = std::move(next_surv);
    }

    // 7. Final God-Equation policy STRICTLY over surviving halving candidates `surv`!
    //    Eliminated / unrolled actions NEVER resurrect with stale Rung-3 scores!
    std::vector<std::uint8_t> in_surv(static_cast<Sz>(A), 0U);
    for (int idx : surv) {
        in_surv[static_cast<Sz>(idx)] = 1U;
    }
    float mx_s = -1.0e30F;
    int best_i = surv[0];
    for (int idx : surv) {
        const float sc =
            use_tau ? (log_pi[static_cast<Sz>(idx)] + res.q_r4[idx] * inv_eff_tau) : res.q_r4[idx];
        if (sc > mx_s) {
            mx_s = sc;
            best_i = idx;
        }
    }
    const int pre_guard_best_i = best_i;
    float sm_s = 0.0F;
    for (int i = 0; i < A; ++i) {
        res.base.q_bar[i] = res.q_r4[i];
        if (in_surv[static_cast<Sz>(i)] == 0U) {
            res.base.sigma_star[i] = 0.0F;
            continue;
        }
        const float sc = use_tau ? (log_pi[static_cast<Sz>(i)] + res.q_r4[i] * inv_eff_tau)
                                 : (res.q_r4[i] * 100.0F);
        const float m_use = use_tau ? mx_s : (mx_s * 100.0F);
        res.base.sigma_star[i] = std::exp(std::max(-60.0F, sc - m_use));
        sm_s += res.base.sigma_star[i];
    }
    for (int idx : surv) {
        res.base.sigma_star[idx] /= std::max(sm_s, 1.0e-30F);
    }
    // 7b. Optional Independent Confirmation Batch + Paired Student-t LCB
    //     Eliminates post-selection bias whenever best_i != prior_best (Frontier §1.3)!
    const int hi_kc = std::min(max_worlds_, max_roll_lanes_ / 2);
    if (cfg.confirm_worlds > 0 && best_i != prior_best && hi_kc >= 2) {
        const int Kc = std::clamp(cfg.confirm_worlds, std::min(4, hi_kc), hi_kc);
        V72SearchConfig cbc{
            base_mode,
            Kc,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed ^ static_cast<U64>(0xC0AF123456789ABULL),
            payoff_vec
        };
        // Confirmation sampling only consumes last_worlds_dev() / last_world_valid_dev() /
        // riichi_invalid_worlds; sample_worlds_only skips world injection, descriptor tiling,
        // PrivQCritic forward, and GodEq reduction completely.
        V72SearchStateInput c_st = st_in;
        c_st.legal_count = 1;
        c_st.eq_logits_opt = nullptr;
        const int confirm_riichi_invalid =
            base_.sample_worlds_only(actor, bnet_opt, c_st, cbc, stream);
        int Kc_eff = (confirm_riichi_invalid >= Kc) ? 0 : Kc;
        const int* d_cperm = nullptr;
        std::vector<int> c_valid;
        if (Kc_eff > 0 && confirm_riichi_invalid > 0 && base_.last_world_valid_dev() != nullptr) {
            ck(cudaMemcpyAsync(
                   h_world_valid_pin_,
                   base_.last_world_valid_dev(),
                   static_cast<Sz>(Kc) * sizeof(std::uint8_t),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 confirm wvalid d2h");
            ck(cudaStreamSynchronize(stream), "r4 confirm wvalid sync");
            c_valid.reserve(static_cast<Sz>(Kc));
            for (int k = 0; k < Kc; ++k) {
                if (h_world_valid_pin_[k] != 0U) {
                    c_valid.push_back(k);
                }
            }
            if (c_valid.empty()) {
                Kc_eff = 0;
            } else if (static_cast<int>(c_valid.size()) < Kc) {
                Kc_eff = static_cast<int>(c_valid.size());
                ck(cudaMemcpyAsync(
                       d_world_perm_,
                       c_valid.data(),
                       static_cast<Sz>(Kc_eff) * sizeof(int),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "r4 confirm wperm h2d");
                d_cperm = d_world_perm_;
            }
        }
        if (Kc_eff < 2) {
            // Abort confirmation rollout cleanly when < 2 valid confirmation worlds survive hard
            // declared-Riichi tenpai validation (avoids invalid Riichi rollouts and 1-world zero-SE
            // SPARTA confirmation overrides).
            res.confirm_eb_lower = 0.0F;
            res.confirm_worlds_run = 0;
            if (cfg.use_sparta_guard) {
                best_i = prior_best;
            }
        } else {
            v72_r3_unpack_bnet_worlds_kernel<<<
                static_cast<unsigned int>(Kc_eff),
                128U,
                0U,
                stream>>>(
                {base_.last_worlds_dev(),
                 d_cperm,
                 d_opp_hands_,
                 d_opp_aka_,
                 d_wall_bag_,
                 d_wall_aka_,
                 d_world_seeds_,
                 Kc_eff,
                 cfg.rng_seed ^ static_cast<U64>(0xBEEF72009911ULL)}
            );
            batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, Kc_eff, stream);
            mahcu::BeliefWorldInjectViews civ = iv;
            civ.num_worlds = Kc_eff;
            batch_worlds_->inject_belief_worlds_async(civ, stream);

            const std::vector<int> pair_cands = {best_i, prior_best};
            run_rollout_wave(
                pair_cands,
                0,
                Kc_eff,
                res.best_continuation_policy,
                c_valid.empty() ? nullptr : c_valid.data()
            );
            const double prior_delta = use_tau
                ? (static_cast<double>(eff_tb) *
                   (static_cast<double>(log_pi[static_cast<Sz>(best_i)]) -
                    static_cast<double>(log_pi[static_cast<Sz>(prior_best)])))
                : 0.0;
            std::vector<double> c_diffs(static_cast<Sz>(Kc_eff), 0.0);
            double c_mean = 0.0;
            for (int k = 0; k < Kc_eff; ++k) {
                double u_best = static_cast<double>(h_leaf_util_pin_[k]);
                double u_prior = static_cast<double>(h_leaf_util_pin_[Kc_eff + k]);
                if (is_oorasu && !cfg.ataraxos_core) {
                    u_best = 0.5 * u_best + 0.5 * static_cast<double>(res.q_r3[best_i]);
                    u_prior = 0.5 * u_prior + 0.5 * static_cast<double>(res.q_r3[prior_best]);
                }
                c_diffs[static_cast<Sz>(k)] = prior_delta + (u_best - u_prior);
                c_mean += c_diffs[static_cast<Sz>(k)];
            }
            c_mean /= static_cast<double>(Kc_eff);
            double c_ss = 0.0;
            for (int k = 0; k < Kc_eff; ++k) {
                const double df = c_diffs[static_cast<Sz>(k)] - c_mean;
                c_ss += df * df;
            }
            const double c_se = std::sqrt(
                c_ss / (static_cast<double>(Kc_eff) * static_cast<double>(std::max(1, Kc_eff - 1)))
            );
            // Paired one-sided Student-t confirmation LCB on independent fresh worlds Kc_eff
            // (Cornish-Fisher expansion of t_{1-alpha, df} matching one-sided normal quantile
            // z_base).
            const double z_base = std::max(1.645, static_cast<double>(cfg.sparta_z));
            const double df = static_cast<double>(std::max(1, Kc_eff - 1));
            const double z2 = z_base * z_base;
            const double z3 = z2 * z_base;
            const double z5 = z3 * z2;
            const double t_crit = z_base + (z3 + z_base) / (4.0 * df) +
                (5.0 * z5 + 16.0 * z3 + 3.0 * z_base) / (96.0 * df * df);
            const double confirm_lcb = c_mean - t_crit * c_se;
            res.confirm_eb_lower = static_cast<float>(confirm_lcb);
            res.confirm_worlds_run = Kc_eff;
            if (cfg.use_sparta_guard && confirm_lcb <= 0.0) {
                best_i = prior_best;
            }
        }
    } else if (
        cfg.use_sparta_guard && best_i != prior_best && res.sparta_z_vs_prior < cfg.sparta_z
    ) {
        best_i = prior_best;
    }
    res.base.best_idx = best_i;
    res.base.best_mahcu_action = cand_mahcu_all[best_i];
    res.base.v_god =
        use_tau ? (eff_tb * (mx_s + std::log(std::max(sm_s, 1.0e-30F)))) : res.q_r4[best_i];
    if (cert_bottom_idx >= 0) {
        res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
    }
    fill_override_diag(
        res,
        pre_guard_best_i,
        worlds_valid_reported,
        K,
        D,
        eff_tau,
        true,
        true,
        static_cast<float>(last_prior_se),
        last_prior_z_raw
    );
    return res;
}

}  // namespace hydra3::v72
