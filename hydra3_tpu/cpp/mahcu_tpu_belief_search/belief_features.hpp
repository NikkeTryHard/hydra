#pragma once

#include "belief_util.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

struct SuitDecompShanten {
    struct OutCtx {
        int gd = 0;
        int base_minus_of = 0;
        int kd = 0;
        int pd = 0;
        int okd = 0;
        int opd = 0;
        ShDp32 d_other_dp[3] = {};
    };

    int tsets = 4;
    bool allow_special = true;
    int base_code[4] = {};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    ShDp32 base_dp[4] = {};
    ShDp32 pair_dp[6] = {};
    ShDp32 other_dp[4] = {};
    ShDp32 s_minus_dp[34] = {};
    ShDp32 s_plus_dp[34] = {};
    int sh_minus[34] = {};
    int sh_plus[34] = {};
    int out_list[34] = {};
    int n_out = 0;
    int in_list[34] = {};
    int n_in = 0;

    static constexpr int face_suit(int f) noexcept {
        return (f >= 27) ? 3 : (f / 9);
    }

    void build(const Tables& tb, const u8 h34[34], const u8 avail[34], int mc) noexcept {
        tsets = (mc <= 4) ? (4 - mc) : 0;
        allow_special = (mc == 0);
        base_code[0] = 0;
        base_code[1] = 0;
        base_code[2] = 0;
        base_code[3] = static_cast<int>(kSuitCodeCount);
        base_pairs = 0;
        base_kinds = 0;
        base_opairs = 0;
        base_okinds = 0;
        n_out = 0;
        n_in = 0;
        for (int f = 0; f < 34; ++f) {
            const int c = static_cast<int>(h34[f]);
            const int g = face_suit(f);
            if (c > 0) {
                base_code[g] += c * v71_detail::shanten_group_delta(f);
                out_list[n_out++] = f;
                ++base_kinds;
                if (c >= 2) {
                    ++base_pairs;
                }
                if (is_orphan_tile(f)) {
                    ++base_okinds;
                    if (c >= 2) {
                        ++base_opairs;
                    }
                }
            }
            if (avail[f] > 0U && c < 4) {
                in_list[n_in++] = f;
            }
        }
        for (int g = 0; g < 4; ++g) {
            base_dp[g] = unpack_dp32_cpu(shanten_word(tb, base_code[g]));
        }
        pair_dp[0] = merge_dp32_cpu(base_dp[0], base_dp[1]);
        pair_dp[1] = merge_dp32_cpu(base_dp[0], base_dp[2]);
        pair_dp[2] = merge_dp32_cpu(base_dp[0], base_dp[3]);
        pair_dp[3] = merge_dp32_cpu(base_dp[1], base_dp[2]);
        pair_dp[4] = merge_dp32_cpu(base_dp[1], base_dp[3]);
        pair_dp[5] = merge_dp32_cpu(base_dp[2], base_dp[3]);
        other_dp[0] = merge_dp32_cpu(pair_dp[3], base_dp[3]);
        other_dp[1] = merge_dp32_cpu(pair_dp[5], base_dp[0]);
        other_dp[2] = merge_dp32_cpu(pair_dp[2], base_dp[1]);
        other_dp[3] = merge_dp32_cpu(pair_dp[0], base_dp[2]);

        for (int i = 0; i < n_out; ++i) {
            const int of = out_list[i];
            const int gd = face_suit(of);
            s_minus_dp[of] = unpack_dp32_cpu(
                shanten_word(tb, base_code[gd] - v71_detail::shanten_group_delta(of))
            );
            int sh = combine_at_t32_cpu(other_dp[gd], s_minus_dp[of], tsets) - 1;
            if (allow_special) {
                const int co = static_cast<int>(h34[of]);
                const int kd = base_kinds - (co == 1 ? 1 : 0);
                const int pd = base_pairs - (co == 2 ? 1 : 0);
                const int mk = (kd < 7) ? (7 - kd) : 0;
                const int dp = 6 - pd + mk;
                const bool oo = is_orphan_tile(of);
                const int okd = base_okinds - ((oo && co == 1) ? 1 : 0);
                const int opd = base_opairs - ((oo && co == 2) ? 1 : 0);
                const int dor = 13 - okd - ((opd > 0) ? 1 : 0);
                sh = (dp < sh) ? dp : sh;
                sh = (dor < sh) ? dor : sh;
            }
            sh_minus[of] = sh;
        }
        for (int i = 0; i < n_in; ++i) {
            const int inf = in_list[i];
            const int ga = face_suit(inf);
            s_plus_dp[inf] = unpack_dp32_cpu(
                shanten_word(tb, base_code[ga] + v71_detail::shanten_group_delta(inf))
            );
            int sh = combine_at_t32_cpu(other_dp[ga], s_plus_dp[inf], tsets) - 1;
            if (allow_special) {
                const int ci = static_cast<int>(h34[inf]);
                const int ki = base_kinds + (ci == 0 ? 1 : 0);
                const int pi = base_pairs + (ci == 1 ? 1 : 0);
                const int mk = (ki < 7) ? (7 - ki) : 0;
                const int dp = 6 - pi + mk;
                const bool oi = is_orphan_tile(inf);
                const int oki = base_okinds + ((oi && ci == 0) ? 1 : 0);
                const int opi = base_opairs + ((oi && ci == 1) ? 1 : 0);
                const int dor = 13 - oki - ((opi > 0) ? 1 : 0);
                sh = (dp < sh) ? dp : sh;
                sh = (dor < sh) ? dor : sh;
            }
            sh_plus[inf] = sh;
        }
    }

    OutCtx make_out_ctx(const u8 h34[34], int of, unsigned in_smask) const noexcept {
        OutCtx ctx{};
        const int gd = face_suit(of);
        ctx.gd = gd;
        ctx.base_minus_of = base_code[gd] - v71_detail::shanten_group_delta(of);
        if (allow_special) {
            const int co = static_cast<int>(h34[of]);
            ctx.kd = base_kinds - (co == 1 ? 1 : 0);
            ctx.pd = base_pairs - (co == 2 ? 1 : 0);
            const bool oo = is_orphan_tile(of);
            ctx.okd = base_okinds - ((oo && co == 1) ? 1 : 0);
            ctx.opd = base_opairs - ((oo && co == 2) ? 1 : 0);
        }
        for (int slot = 0; slot < 3; ++slot) {
            const int ga_s = (slot < gd) ? slot : (slot + 1);
            if ((in_smask & (1U << static_cast<unsigned>(ga_s))) != 0U) {
                ctx.d_other_dp[slot] =
                    merge_dp32_cpu(s_minus_dp[of], pair_dp[complement_pair_idx_cpu(gd, ga_s)]);
            }
        }
        return ctx;
    }

    int eval_swap(const Tables& tb, const u8 h34[34], const OutCtx& ctx, int inf) const noexcept {
        const int ga = face_suit(inf);
        int sh = 0;
        if (ga == ctx.gd) {
            const int code = ctx.base_minus_of + v71_detail::shanten_group_delta(inf);
            const ShDp32 w_dp = unpack_dp32_cpu(shanten_word(tb, code));
            sh = combine_at_t32_cpu(other_dp[ctx.gd], w_dp, tsets) - 1;
        } else {
            const int slot = (ga < ctx.gd) ? ga : (ga - 1);
            sh = combine_at_t32_cpu(ctx.d_other_dp[slot], s_plus_dp[inf], tsets) - 1;
        }
        if (allow_special) {
            const int ci = static_cast<int>(h34[inf]);
            const int k_sw = ctx.kd + (ci == 0 ? 1 : 0);
            const int p_sw = ctx.pd + (ci == 1 ? 1 : 0);
            const int mk = (k_sw < 7) ? (7 - k_sw) : 0;
            const int dp = 6 - p_sw + mk;
            const bool oi = is_orphan_tile(inf);
            const int ok_sw = ctx.okd + ((oi && ci == 0) ? 1 : 0);
            const int op_sw = ctx.opd + ((oi && ci == 1) ? 1 : 0);
            const int dor = 13 - ok_sw - ((op_sw > 0) ? 1 : 0);
            sh = (dp < sh) ? dp : sh;
            sh = (dor < sh) ? dor : sh;
        }
        return sh;
    }
};

struct OpenYakuMeta {
    bool is_concealed = true;
    bool guaranteed_yaku = false;
    bool open_tanyao = true;
    bool open_has_honor = false;
    bool open_all_pung = true;
    bool open_all_outside = true;
    u8 open_suit_mask = 0U;
    u8 yakuhai_mask = 0U;
    u32 open_chow_mask = 0U;
    u32 open_pung_mask = 0U;
};

struct OpenTplRootCache {
    float bf[34] = {};
    float log_bf[34] = {};
    int n_nf_av2 = 0;
    float inv_tot_m1 = 0.0F;
    bool valid = false;
    bool has_log_bf = false;
};

struct OpenTplHoistCtx {
    const OpenTplRootCache* b1_cache = nullptr;
    const int* unseen_av34 = nullptr;
    int unseen_n_av3 = 0;
    bool ru_matches_root = false;
    float inv_tot_m2 = -1.0F;
};

struct BeliefGameMeta {
    int unseen_37[37] = {};
    int zone_sz[4] = {};
    u64 genb[3] = {};
    int opp_progress[3] = {};
    int opp_disc_cnt[3] = {};
    int opp_melds[3] = {};
    int riichi_mask = 0;
    double log_b1[4][37] = {};
    OpenYakuMeta opp_yaku[3] = {};
    // Per-root hoisted B1/B2 caches (populated ONCE per root via
    // hoist_belief_game_meta_caches). Default-initialized false so standalone
    // unit-test callers with bare BeliefGameMeta keep 100% identical unhoisted
    // fallback behavior.
    bool has_hoisted_b2_cal = false;
    bool hoisted_b2_is_nwm = false;
    float hoisted_b2_logit_bias = 0.0F;
    float b2_cal[3][34] = {};
    float p_b2_tenpai[3] = {};
    float wp_base[3][34] = {};
    float wp_base_sum[3] = {};
    float open_inv_tot_m2[3] = {};
    int wp_first_ok[3] = {-1, -1, -1};
    bool has_hoisted_log_b1 = false;
    int unseen_av34[34] = {};
    int unseen_n_av3 = 0;
    float wb1_base[4][37] = {};
    float log_b1_34[3][34] = {};
    OpenTplRootCache open_tpl_cache[3] = {};
};

inline float calibrate_b2_prob(float raw_p, float b2_logit_bias) noexcept {
    if (!std::isfinite(raw_p)) {
        return 0.0F;
    }
    const float p = std::clamp(raw_p, 0.0F, 1.0F);
    if (b2_logit_bias == 0.0F) {
        return p;
    }
    const float pc = std::clamp(p, 1.0e-6F, 1.0F - 1.0e-6F);
    const float logit = std::log(pc / (1.0F - pc)) + b2_logit_bias;
    return 1.0F / (1.0F + std::exp(-logit));
}

inline float compute_b2_cal_row(
    const float* b2_row,
    float b2_logit_bias,
    float b2_cal[34],
    bool b2_is_nwm = false
) noexcept {
    if (b2_row == nullptr) {
        std::memset(b2_cal, 0, 34U * sizeof(float));
        return 0.0F;
    }
    if (b2_is_nwm) {
        double mass = 0.0;
        for (int f = 0; f < 34; ++f) {
            const float q = std::isfinite(b2_row[f]) ? std::clamp(b2_row[f], 0.0F, 1.0F) : 0.0F;
            b2_cal[f] = q;
            mass += static_cast<double>(q);
        }
        const float p_tenpai = std::clamp(static_cast<float>(mass), 0.0F, 1.0F);
        const float denom = std::max(p_tenpai, 1.0e-6F);
        for (int f = 0; f < 34; ++f) {
            b2_cal[f] /= denom;
        }
        return p_tenpai;
    }
    double p_none = 1.0;
    for (int f = 0; f < 34; ++f) {
        const float cal = calibrate_b2_prob(b2_row[f], b2_logit_bias);
        b2_cal[f] = cal;
        p_none *= (1.0 - static_cast<double>(cal));
    }
    return std::clamp(static_cast<float>(1.0 - p_none), 0.0F, 1.0F);
}

inline float compute_non_riichi_tenpai_prob(
    int melds,
    int disc_cnt,
    float p_b2_tenpai,
    bool is_def
) noexcept {
    const int m = clamp_int(melds, 0, 4);
    const float prog = static_cast<float>(std::max(0, disc_cnt));
    float p_tenpai = 0.0F;
    if (m == 0) {
        const float p_prior =
            (prog >= 10.0F) ? std::clamp((prog - 9.0F) * 0.04F, 0.0F, 0.25F) : 0.0F;
        p_tenpai = std::clamp(std::max(p_b2_tenpai, p_prior), 0.0F, 0.45F);
    } else if (m == 1) {
        const float p_prior = std::clamp(0.12F + 0.025F * prog, 0.12F, 0.48F);
        p_tenpai =
            std::clamp(0.55F * p_prior + 0.45F * std::max(p_b2_tenpai, p_prior), 0.10F, 0.62F);
    } else if (m == 2) {
        const float p_prior = std::clamp(0.28F + 0.028F * prog, 0.28F, 0.65F);
        p_tenpai =
            std::clamp(0.50F * p_prior + 0.50F * std::max(p_b2_tenpai, p_prior), 0.25F, 0.78F);
    } else {
        p_tenpai = std::clamp(0.68F + 0.02F * prog, 0.68F, 0.88F);
    }
    if (is_def && (m >= 1 || prog >= 8.0F)) {
        return std::clamp(p_tenpai * 1.25F, 0.0F, 0.95F);
    }
    return p_tenpai;
}

inline float non_riichi_tenpai_u01(u64 seed, int kw, int z) noexcept {
    u64 st = splitmix64(
        seed ^ (static_cast<u64>(kw) * 0xD6E8FEB86659FD93ULL) ^
        (static_cast<u64>(z + 1) * 0x94D049BB133111EBULL)
    );
    return rng_u01(st);
}

inline constexpr float kRepairGumbelTemp = 0.35F;

inline float gumbel01_from_hash(u64 h) noexcept {
    const float u_raw = static_cast<float>((h >> 9U) & 0x7FFFFFU) * (1.0F / 8388608.0F);
    const float u = std::clamp(u_raw, 1.0e-6F, 1.0F - 1.0e-6F);
    return -std::log(-std::log(u));
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
