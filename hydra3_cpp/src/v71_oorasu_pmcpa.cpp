#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "hydra3/v71/oorasu_pmcpa.hpp"

namespace hydra3::v71 {
namespace {

constexpr std::uint8_t kMjaiActionTsumo = 73U;
constexpr std::uint8_t kMjaiActionRon = 74U;
constexpr std::uint8_t kDescKindRon = 9U;
constexpr std::uint8_t kDescKindTsumo = 10U;
constexpr int kMaxCandPerDec = 128;

[[nodiscard]] bool beats_kamicha(std::int64_t sa, int wa, std::int64_t sb, int wb) noexcept {
    return (sa > sb) || (sa == sb && wa < wb);
}

[[nodiscard]] int first_place_seat(
    const std::array<std::int32_t, 4>& s,
    const std::array<std::uint8_t, 4>& w
) noexcept {
    int p = 0;
    std::int64_t bs = s[0];
    int bw = static_cast<int>(w[0]);
    for (int i = 1; i < 4; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (beats_kamicha(s[ui], static_cast<int>(w[ui]), bs, bw)) {
            p = i;
            bs = s[ui];
            bw = static_cast<int>(w[ui]);
        }
    }
    return p;
}

// Conservative fallback placement probabilities when no grp_v71.bin is loaded:
// concentrates mass on current rank with realistic spread toward adjacent ranks.
[[nodiscard]] std::array<float, 4> scores_fallback_p4(
    const std::array<std::int32_t, 4>& scores4,
    const std::array<std::uint8_t, 4>& init_wind4,
    int seat
) noexcept {
    const int rk = oorasu_rank_of_seat(scores4, init_wind4, seat);
    static constexpr std::array<std::array<float, 4>, 4> kBase{{
        {0.78F, 0.16F, 0.05F, 0.01F},
        {0.18F, 0.58F, 0.19F, 0.05F},
        {0.05F, 0.22F, 0.53F, 0.20F},
        {0.02F, 0.08F, 0.22F, 0.68F},
    }};
    return kBase[static_cast<std::size_t>(std::clamp(rk, 0, 3))];
}

[[nodiscard]] kernels::V71AllLastPmcpaConfig make_pmcpa_config(
    const V71OorasuOptions& opt,
    float tau,
    int round_limit_override = -1
) noexcept {
    kernels::V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = opt.ppo_lambda;
    cfg.tau_al = tau;
    cfg.target_score = opt.target_score;
    cfg.round_limit = (round_limit_override >= 0) ? round_limit_override : opt.round_limit;
    cfg.sudden_death_rounds = opt.sudden_death_rounds;
    cfg.enable_tobi = opt.rules.enable_tobi;
    cfg.enable_west_round = opt.rules.enable_west_round;
    cfg.enable_agariyame = opt.rules.enable_agariyame;
    return cfg;
}

template <typename T>
void h2d_async(T* dst, const std::vector<T>& src, cudaStream_t stream) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpyAsync(
                dst,
                src.data(),
                src.size() * sizeof(T),
                cudaMemcpyHostToDevice,
                stream
            ),
            "v71 oorasu H2D"
        );
    }
}

}  // namespace

std::array<std::int32_t, 4> oorasu_apply_win_scores(
    const V71OorasuDecisionMeta& m,
    bool is_tsumo,
    std::int32_t win_pts
) noexcept {
    std::array<std::int32_t, 4> s = m.scores4;
    const auto seat = static_cast<std::size_t>(std::min<std::uint8_t>(m.seat, 3U));
    const auto dlr = static_cast<std::size_t>(std::min<std::uint8_t>(m.dealer, 3U));
    const auto honba_n = static_cast<std::int64_t>(m.honba);
    const std::int64_t kyo_pts = static_cast<std::int64_t>(m.kyotaku) * 1000;
    if (!is_tsumo) {
        const std::int64_t pay = static_cast<std::int64_t>(win_pts) + 300 * honba_n;
        s[seat] = static_cast<std::int32_t>(static_cast<std::int64_t>(s[seat]) + pay + kyo_pts);
        if (m.ron_target_seat < 4U && m.ron_target_seat != m.seat) {
            const auto tgt = static_cast<std::size_t>(m.ron_target_seat);
            s[tgt] = static_cast<std::int32_t>(static_cast<std::int64_t>(s[tgt]) - pay);
        }
        return s;
    }
    const std::int64_t basic = (win_pts > 0) ? static_cast<std::int64_t>(win_pts) : 0;
    const std::int64_t ko_pay = ((basic + 99) / 100) * 100;
    const std::int64_t oya_pay = ((2 * basic + 99) / 100) * 100;
    if (seat == dlr) {
        const std::int64_t each = oya_pay + 100 * honba_n;
        for (std::size_t p = 0U; p < 4U; ++p) {
            const std::int64_t delta =
                (p == seat) ? (3 * oya_pay + 300 * honba_n + kyo_pts) : -each;
            s[p] = static_cast<std::int32_t>(static_cast<std::int64_t>(s[p]) + delta);
        }
    } else {
        const std::int64_t k_out = ko_pay + 100 * honba_n;
        const std::int64_t o_out = oya_pay + 100 * honba_n;
        for (std::size_t p = 0U; p < 4U; ++p) {
            std::int64_t delta = -k_out;
            if (p == seat) {
                delta = 2 * ko_pay + oya_pay + 300 * honba_n + kyo_pts;
            } else if (p == dlr) {
                delta = -o_out;
            }
            s[p] = static_cast<std::int32_t>(static_cast<std::int64_t>(s[p]) + delta);
        }
    }
    return s;
}

int oorasu_rank_of_seat(
    const std::array<std::int32_t, 4>& scores4,
    const std::array<std::uint8_t, 4>& init_wind4,
    int seat
) noexcept {
    const auto us = static_cast<std::size_t>(std::clamp(seat, 0, 3));
    const std::int64_t ms = scores4[us];
    const int mw = static_cast<int>(init_wind4[us]);
    int rk = 0;
    for (std::size_t p = 0U; p < 4U; ++p) {
        if (p != us && beats_kamicha(scores4[p], static_cast<int>(init_wind4[p]), ms, mw)) {
            ++rk;
        }
    }
    return rk;
}

bool oorasu_game_ends(
    const kernels::V71AllLastPmcpaConfig& cfg,
    const std::array<std::int32_t, 4>& scores4,
    const std::array<std::uint8_t, 4>& init_wind4,
    int round_num,
    int dealer,
    bool dealer_continues
) noexcept {
    const bool tobi =
        cfg.enable_tobi && (scores4[0] < 0 || scores4[1] < 0 || scores4[2] < 0 || scores4[3] < 0);
    const std::int32_t best = std::max({scores4[0], scores4[1], scores4[2], scores4[3]});
    const bool final_r = (round_num >= cfg.round_limit);
    const bool last_ex = (round_num >= cfg.round_limit + cfg.sudden_death_rounds);
    const bool deal_pass = (!dealer_continues) ||
        (cfg.enable_agariyame && first_place_seat(scores4, init_wind4) == dealer);
    const bool west_end = cfg.enable_west_round
        ? ((last_ex && !dealer_continues) || (final_r && deal_pass && best >= cfg.target_score))
        : (final_r && deal_pass);
    return tobi || west_end;
}

V71OorasuPmcpaRunner::V71OorasuPmcpaRunner(V71OorasuOptions opt, int max_batch)
    : opt_(std::move(opt)) {
    if (!opt_.enabled) {
        return;
    }
    if (!opt_.grp_path.empty()) {
        grp_ = std::make_unique<V71GrpMarkovTable>();
        grp_->load_h3grp1(opt_.grp_path);
    }
    const int init_b = std::max(1, std::min(max_batch, 64));
    ensure_capacity(init_b, init_b * kMaxCandPerDec);
}

void V71OorasuPmcpaRunner::ensure_capacity(int need_batch, int need_cands) {
    if (need_batch <= max_batch_ && need_cands <= max_cands_) {
        return;
    }
    max_batch_ = std::max({need_batch, 16, max_batch_ * 2});
    max_cands_ = std::max({need_cands, max_batch_ * 32, max_cands_ * 2});
    const auto b = static_cast<std::size_t>(max_batch_);
    const auto c = static_cast<std::size_t>(max_cands_);
    ArenaPlanner p;
    // Align float4-loaded buffers (ryukyoku_p4, cont_p4) to 256B so H100 float4 loads always hit.
    const std::size_t o_sc = p.reserve<std::int32_t>(b * 4U, 64U);
    const std::size_t o_wd = p.reserve<std::int32_t>(c, 64U);
    const std::size_t o_dd = p.reserve<std::int32_t>(c, 64U);
    const std::size_t o_of = p.reserve<std::uint32_t>(b, 64U);
    const std::size_t o_st = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_lc = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_iw = p.reserve<std::uint8_t>(b * 4U, 64U);
    const std::size_t o_dl = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_rn = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_ky = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_hb = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_wk = p.reserve<std::uint8_t>(c, 64U);
    const std::size_t o_wt = p.reserve<std::uint8_t>(c, 64U);
    const std::size_t o_dw = p.reserve<std::uint8_t>(c, 64U);
    const std::size_t o_rm = p.reserve<std::uint8_t>(c, 64U);
    const std::size_t o_ch = p.reserve<std::uint8_t>(b, 64U);
    const std::size_t o_pr = p.reserve<float>(c, 256U);
    const std::size_t o_wp = p.reserve<float>(c, 256U);
    const std::size_t o_dp = p.reserve<float>(c, 256U);
    const std::size_t o_ry = p.reserve<float>(c * 4U, 256U);
    const std::size_t o_cp = p.reserve<float>(c * 4U, 256U);
    const std::size_t o_lo = p.reserve<float>(c, 256U);
    arena_.allocate(p.total_bytes(256U));
    d_scores4_ = arena_.at<std::int32_t>(o_sc);
    d_win_delta_ = arena_.at<std::int32_t>(o_wd);
    d_di_delta_ = arena_.at<std::int32_t>(o_dd);
    d_offsets_ = arena_.at<std::uint32_t>(o_of);
    d_seat_ = arena_.at<std::uint8_t>(o_st);
    d_lc_ = arena_.at<std::uint8_t>(o_lc);
    d_init_wind4_ = arena_.at<std::uint8_t>(o_iw);
    d_dealer_ = arena_.at<std::uint8_t>(o_dl);
    d_round_num_ = arena_.at<std::uint8_t>(o_rn);
    d_kyotaku_ = arena_.at<std::uint8_t>(o_ky);
    d_honba_ = arena_.at<std::uint8_t>(o_hb);
    d_win_kind_ = arena_.at<std::uint8_t>(o_wk);
    d_win_tgt_ = arena_.at<std::uint8_t>(o_wt);
    d_di_winner_ = arena_.at<std::uint8_t>(o_dw);
    d_ryu_mask_ = arena_.at<std::uint8_t>(o_rm);
    d_chosen_ = arena_.at<std::uint8_t>(o_ch);
    d_prior_ = arena_.at<float>(o_pr);
    d_win_prob_ = arena_.at<float>(o_wp);
    d_di_prob_ = arena_.at<float>(o_dp);
    d_ryu_p4_ = arena_.at<float>(o_ry);
    d_cont_p4_ = arena_.at<float>(o_cp);
    d_logits_out_ = arena_.at<float>(o_lo);
}

std::array<float, 4> V71OorasuPmcpaRunner::lookup_p4(
    const V71KyokuState& st,
    int seat
) const noexcept {
    if (grp_ && grp_->has_offline_model()) {
        return grp_->seat_placement_probs(st, std::clamp(seat, 0, 3));
    }
    return scores_fallback_p4(st.scores, st.init_wind, seat);
}

namespace {

struct OorasuHostBatch {
    std::vector<std::size_t> kept;
    std::vector<std::int32_t> scores4;
    std::vector<std::uint8_t> seat;
    std::vector<std::uint8_t> lc;
    std::vector<std::uint8_t> init_wind4;
    std::vector<std::uint8_t> dealer;
    std::vector<std::uint8_t> round_num;
    std::vector<std::uint8_t> kyotaku;
    std::vector<std::uint8_t> honba;
    std::vector<std::uint32_t> offsets;
    std::vector<float> prior;
    std::vector<float> win_prob;
    std::vector<float> di_prob;
    std::vector<float> ryu_p4;
    std::vector<float> cont_p4;
    std::vector<std::int32_t> win_delta;
    std::vector<std::int32_t> di_delta;
    std::vector<std::uint8_t> win_kind;
    std::vector<std::uint8_t> win_tgt;
    std::vector<std::uint8_t> di_winner;
    std::vector<std::uint8_t> ryu_mask;

    void rollback_cands(std::size_t cand_base) {
        prior.resize(cand_base);
        win_prob.resize(cand_base);
        win_kind.resize(cand_base);
        win_tgt.resize(cand_base);
        win_delta.resize(cand_base);
        di_prob.resize(cand_base);
        di_winner.resize(cand_base);
        di_delta.resize(cand_base);
        ryu_mask.resize(cand_base);
        ryu_p4.resize(cand_base * 4U);
        cont_p4.resize(cand_base * 4U);
    }
};

struct OorasuPackContext {
    const kernels::V71AllLastPmcpaConfig* cfg = nullptr;
    const V71OorasuOptions* opt = nullptr;
    const V71OorasuPmcpaRunner* runner = nullptr;
    std::span<const std::uint8_t> cand_codes;
    bool is_action_kind = false;
    std::size_t cand_stride = 0U;
    const float* h_logits = nullptr;
};

void pack_oorasu_decision(
    std::size_t idx,
    const V71OorasuDecisionMeta& m,
    std::uint32_t in_offset,
    std::uint8_t lc,
    const OorasuPackContext& ctx,
    OorasuHostBatch& b
) {
    const auto off_in = static_cast<std::size_t>(in_offset);
    const bool is_tsumo_win = (m.can_tsumo != 0U && m.tsumo_basic_pts > 0);
    const int seat = static_cast<int>(std::min<std::uint8_t>(m.seat, 3U));
    const int dlr = static_cast<int>(std::min<std::uint8_t>(m.dealer, 3U));
    const int rnd = static_cast<int>(m.round_num);

    std::int32_t eff_win_pts = is_tsumo_win ? m.tsumo_basic_pts : m.ron_pts;
    const std::int32_t ura1_pts = is_tsumo_win ? m.tsumo_basic_ura1 : m.ron_pts_ura1;
    // Riichi ura-dora & permanent-furiten guard: only allow Riichi Minogashi when even +1 ura-dora
    // still ends the game in 4th place (only applies when ura-dora is enabled by the ruleset).
    if (ctx.opt->rules.enable_ura_dora && m.riichi_accepted != 0U && m.win_yakuman == 0U &&
        ura1_pts > eff_win_pts) {
        const auto s_u1 = oorasu_apply_win_scores(m, is_tsumo_win, ura1_pts);
        const bool ends_u1 = oorasu_game_ends(*ctx.cfg, s_u1, m.init_wind4, rnd, dlr, seat == dlr);
        const int rk_u1 = oorasu_rank_of_seat(s_u1, m.init_wind4, seat);
        if (!ends_u1 || rk_u1 < 3) {
            eff_win_pts = ura1_pts;
        }
    }

    const auto s_win = oorasu_apply_win_scores(m, is_tsumo_win, eff_win_pts);
    V71KyokuState st_cur{};
    st_cur.grand_kyoku = std::min<std::uint8_t>(m.round_num, 15U);
    st_cur.honba = m.honba;
    st_cur.kyotaku = m.kyotaku;
    st_cur.scores = m.scores4;
    st_cur.init_wind = m.init_wind4;
    const std::array<float, 4> cur_p4 = ctx.runner->lookup_p4(st_cur, seat);

    V71KyokuState st_post_win = st_cur;
    st_post_win.scores = s_win;
    st_post_win.kyotaku = 0U;
    if (seat == dlr) {
        st_post_win.honba = static_cast<std::uint8_t>(std::min<int>(255, int{m.honba} + 1));
    } else {
        st_post_win.grand_kyoku =
            static_cast<std::uint8_t>(std::min<int>(15, static_cast<int>(m.round_num) + 1));
        st_post_win.honba = 0U;
    }
    const std::array<float, 4> win_cont_p4 = ctx.runner->lookup_p4(st_post_win, seat);

    // On Haitei/Houtei (live_wall == 0), include all known opponent Riichi seats in pass_ryu_mask
    // as a conservative minimum-tenpai floor so passing never credits Hero with +3000 against a
    // Riichi opponent or falsely treats a Riichi dealer as noten (preventing false game-end).
    const bool is_haitei_houtei = (m.live_wall == 0U);
    const auto opp_rii = static_cast<std::uint8_t>(
        (static_cast<unsigned int>(m.opp_riichi_mask) & 0x0FU) &
        ~(1U << static_cast<unsigned int>(seat))
    );
    const std::uint8_t pass_ryu_mask = is_haitei_houtei
        ? static_cast<std::uint8_t>((1U << static_cast<unsigned int>(seat)) | opp_rii)
        : kAllLastNoSeat;
    V71KyokuState st_pass_cont = st_cur;
    if (is_haitei_houtei) {
        const int n_ten = std::popcount(static_cast<unsigned int>(pass_ryu_mask & 0x0FU));
        if (n_ten >= 1 && n_ten <= 3) {
            const std::int32_t gain = 3000 / n_ten;
            const std::int32_t loss = 3000 / (4 - n_ten);
            for (std::size_t p = 0U; p < 4U; ++p) {
                const bool is_ten = ((static_cast<unsigned int>(pass_ryu_mask) >> p) & 1U) != 0U;
                st_pass_cont.scores[p] += is_ten ? gain : -loss;
            }
        }
        st_pass_cont.honba = static_cast<std::uint8_t>(std::min<int>(255, int{m.honba} + 1));
        const bool dlr_ten =
            ((static_cast<unsigned int>(pass_ryu_mask) >> static_cast<unsigned int>(dlr)) & 1U) !=
            0U;
        if (!dlr_ten) {
            st_pass_cont.grand_kyoku =
                static_cast<std::uint8_t>(std::min<int>(15, static_cast<int>(m.round_num) + 1));
        }
    }
    const std::array<float, 4> pass_cont_p4 = ctx.runner->lookup_p4(st_pass_cont, seat);

    bool found_win_cand = false;
    const std::size_t cand_base = b.prior.size();
    for (std::size_t k = 0U; k < static_cast<std::size_t>(lc); ++k) {
        const std::uint8_t code = ctx.is_action_kind ? ctx.cand_codes[off_in + k]
                                                     : ctx.cand_codes[idx * ctx.cand_stride + k];
        const bool is_ron_c =
            ctx.is_action_kind ? (code == kDescKindRon) : (code == kMjaiActionRon);
        const bool is_tsumo_c =
            ctx.is_action_kind ? (code == kDescKindTsumo) : (code == kMjaiActionTsumo);
        const bool is_win_c = (is_ron_c && m.can_ron != 0U && m.ron_pts > 0) ||
            (is_tsumo_c && m.can_tsumo != 0U && m.tsumo_basic_pts > 0);
        found_win_cand = found_win_cand || is_win_c;
        b.prior.push_back(ctx.h_logits[off_in + k]);
        b.di_prob.push_back(0.0F);
        b.di_winner.push_back(kAllLastNoSeat);
        b.di_delta.push_back(0);
        if (is_win_c) {
            b.win_prob.push_back(1.0F);
            b.win_kind.push_back(is_tsumo_c ? kAllLastWinTsumo : kAllLastWinRon);
            b.win_tgt.push_back(is_tsumo_c ? kAllLastNoSeat : m.ron_target_seat);
            b.win_delta.push_back(eff_win_pts);
            b.ryu_mask.push_back(kAllLastNoSeat);
            b.ryu_p4.insert(b.ryu_p4.end(), win_cont_p4.begin(), win_cont_p4.end());
            b.cont_p4.insert(b.cont_p4.end(), win_cont_p4.begin(), win_cont_p4.end());
        } else {
            b.win_prob.push_back(0.0F);
            b.win_kind.push_back(kAllLastWinSelfOnly);
            b.win_tgt.push_back(kAllLastNoSeat);
            b.win_delta.push_back(0);
            b.ryu_mask.push_back(pass_ryu_mask);
            b.ryu_p4.insert(b.ryu_p4.end(), cur_p4.begin(), cur_p4.end());
            b.cont_p4.insert(b.cont_p4.end(), pass_cont_p4.begin(), pass_cont_p4.end());
        }
    }
    if (!found_win_cand) {
        b.rollback_cands(cand_base);
        return;
    }
    b.kept.push_back(idx);
    b.offsets.push_back(static_cast<std::uint32_t>(cand_base));
    b.lc.push_back(lc);
    b.seat.push_back(static_cast<std::uint8_t>(seat));
    b.dealer.push_back(static_cast<std::uint8_t>(dlr));
    b.round_num.push_back(m.round_num);
    b.kyotaku.push_back(m.kyotaku);
    b.honba.push_back(m.honba);
    b.scores4.insert(b.scores4.end(), m.scores4.begin(), m.scores4.end());
    b.init_wind4.insert(b.init_wind4.end(), m.init_wind4.begin(), m.init_wind4.end());
}

}  // namespace

std::size_t V71OorasuPmcpaRunner::apply_host_logits(
    std::span<const V71OorasuDecisionMeta> metas,
    std::span<const std::uint32_t> offsets,
    std::span<const std::uint8_t> legal_count,
    std::span<const std::uint8_t> cand_codes,
    bool is_action_kind,
    std::size_t cand_stride,
    float* h_logits,
    cudaStream_t stream
) {
    if (!opt_.enabled || h_logits == nullptr) {
        return 0U;
    }
    std::vector<std::size_t> active;
    active.reserve(8U);
    for (std::size_t i = 0U; i < metas.size(); ++i) {
        const V71OorasuDecisionMeta& m = metas[i];
        if (m.valid == 0U || m.is_all_last == 0U || legal_count[i] < 2U) {
            continue;
        }
        if ((m.can_ron != 0U && m.ron_pts > 0) || (m.can_tsumo != 0U && m.tsumo_basic_pts > 0)) {
            active.push_back(i);
        }
    }
    if (active.empty()) {
        return 0U;
    }

    auto eff_round_limit = [&](const V71OorasuDecisionMeta& m) noexcept -> int {
        return (m.round_limit >= 0) ? static_cast<int>(m.round_limit) : opt_.round_limit;
    };
    std::vector<int> round_limits;
    round_limits.reserve(2U);
    for (const std::size_t i : active) {
        const int rl = eff_round_limit(metas[i]);
        if (std::ranges::find(round_limits, rl) == round_limits.end()) {
            round_limits.push_back(rl);
        }
    }

    std::size_t total_reranked = 0U;
    for (const int rl : round_limits) {
        kernels::V71AllLastPmcpaConfig cfg = make_pmcpa_config(opt_, opt_.tau_al, rl);

        OorasuHostBatch b{};
        b.kept.reserve(active.size());
        const OorasuPackContext ctx{
            &cfg,
            &opt_,
            this,
            cand_codes,
            is_action_kind,
            cand_stride,
            h_logits,
        };
        for (const std::size_t i : active) {
            if (eff_round_limit(metas[i]) == rl) {
                pack_oorasu_decision(i, metas[i], offsets[i], legal_count[i], ctx, b);
            }
        }
        if (b.kept.empty()) {
            continue;
        }

        const int nb = static_cast<int>(b.kept.size());
        const int nc = static_cast<int>(b.prior.size());
        ensure_capacity(nb, nc);
        h2d_async(d_scores4_, b.scores4, stream);
        h2d_async(d_seat_, b.seat, stream);
        h2d_async(d_offsets_, b.offsets, stream);
        h2d_async(d_lc_, b.lc, stream);
        h2d_async(d_init_wind4_, b.init_wind4, stream);
        h2d_async(d_dealer_, b.dealer, stream);
        h2d_async(d_round_num_, b.round_num, stream);
        h2d_async(d_kyotaku_, b.kyotaku, stream);
        h2d_async(d_honba_, b.honba, stream);
        h2d_async(d_prior_, b.prior, stream);
        h2d_async(d_win_prob_, b.win_prob, stream);
        h2d_async(d_win_delta_, b.win_delta, stream);
        h2d_async(d_di_prob_, b.di_prob, stream);
        h2d_async(d_di_delta_, b.di_delta, stream);
        h2d_async(d_ryu_p4_, b.ryu_p4, stream);
        h2d_async(d_cont_p4_, b.cont_p4, stream);
        h2d_async(d_win_kind_, b.win_kind, stream);
        h2d_async(d_win_tgt_, b.win_tgt, stream);
        h2d_async(d_di_winner_, b.di_winner, stream);
        h2d_async(d_ryu_mask_, b.ryu_mask, stream);

        cfg.batch = nb;
        cfg.cand_cap = nc;
        kernels::V71AllLastPmcpaViews views{};
        views.scores4 = d_scores4_;
        views.seat = d_seat_;
        views.offsets = d_offsets_;
        views.legal_count = d_lc_;
        views.prior_logits = d_prior_;
        views.win_prob = d_win_prob_;
        views.win_delta_pts = d_win_delta_;
        views.deal_in_prob = d_di_prob_;
        views.deal_in_delta_pts = d_di_delta_;
        views.ryukyoku_p4 = d_ryu_p4_;
        views.init_wind4 = d_init_wind4_;
        views.dealer = d_dealer_;
        views.round_num = d_round_num_;
        views.kyotaku = d_kyotaku_;
        views.honba = d_honba_;
        views.win_kind = d_win_kind_;
        views.win_target_seat = d_win_tgt_;
        views.deal_in_winner_seat = d_di_winner_;
        views.ryukyoku_tenpai_mask = d_ryu_mask_;
        views.cont_p4 = d_cont_p4_;
        views.pmcpa_logits_out = d_logits_out_;
        views.chosen_idx_out = d_chosen_;
        kernels::launch_v71_all_last_pmcpa(cfg, views, stream);

        std::vector<float> h_out(static_cast<std::size_t>(nc));
        cuda_check(
            cudaMemcpyAsync(
                h_out.data(),
                d_logits_out_,
                h_out.size() * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "v71 oorasu D2H"
        );
        cuda_check(cudaStreamSynchronize(stream), "v71 oorasu sync");
        for (std::size_t j = 0U; j < b.kept.size(); ++j) {
            const std::size_t orig_i = b.kept[j];
            const auto dst_off = static_cast<std::size_t>(offsets[orig_i]);
            const auto src_off = static_cast<std::size_t>(b.offsets[j]);
            const auto lc = static_cast<std::size_t>(b.lc[j]);
            std::copy_n(h_out.data() + src_off, lc, h_logits + dst_off);
        }
        total_reranked += b.kept.size();
    }
    return total_reranked;
}

bool V71OorasuPmcpaRunner::apply_host_discard_sashikomi_logits(
    const V71OorasuDecisionMeta& m,
    std::span<const std::uint8_t> cand_tiles37,
    const mahcu::DealInTable34& dealin,
    std::span<float> logits
) const noexcept {
    const std::size_t lc = logits.size();
    if (!opt_.enabled || m.valid == 0U || m.is_all_last == 0U || lc < 2U ||
        cand_tiles37.size() != lc) {
        return false;
    }
    const int seat = static_cast<int>(std::min<std::uint8_t>(m.seat, 3U));
    const int dlr = static_cast<int>(std::min<std::uint8_t>(m.dealer, 3U));
    const float lam = opt_.ppo_lambda;
    const float raw_tau = (opt_.sashikomi_tau > 0.0F) ? opt_.sashikomi_tau : opt_.tau_al;
    const float tau = std::max(raw_tau, 1.0e-3F);
    auto rank_util = [lam](int rk) noexcept -> float {
        return (rk == 0) ? 90.0F : ((rk == 1) ? 45.0F : ((rk == 2) ? 0.0F : (-15.0F * lam)));
    };
    auto p4_util = [&rank_util](const std::array<float, 4>& p4) noexcept -> float {
        return p4[0] * rank_util(0) + p4[1] * rank_util(1) + p4[2] * rank_util(2) +
            p4[3] * rank_util(3);
    };

    V71KyokuState st_cur{};
    st_cur.grand_kyoku = std::min<std::uint8_t>(m.round_num, 15U);
    st_cur.honba = m.honba;
    st_cur.kyotaku = m.kyotaku;
    st_cur.scores = m.scores4;
    st_cur.init_wind = m.init_wind4;
    const float u_cont = p4_util(lookup_p4(st_cur, seat));

    const int eff_rlim = (m.round_limit >= 0) ? static_cast<int>(m.round_limit) : opt_.round_limit;
    const kernels::V71AllLastPmcpaConfig cfg = make_pmcpa_config(opt_, tau, eff_rlim);

    std::array<float, kMaxCandPerDec> u_cand{};
    if (lc > u_cand.size()) {
        return false;
    }
    bool any_nonzero_di = false;
    double u_mean = 0.0;
    for (std::size_t k = 0U; k < lc; ++k) {
        const std::uint8_t t37 = cand_tiles37[k];
        if (t37 >= 37U) {
            u_cand[k] = u_cont;
            u_mean += double{u_cand[k]};
            continue;
        }
        const int face = (t37 < 34U) ? int{t37} : ((t37 == 34U) ? 4 : ((t37 == 35U) ? 13 : 22));
        const bool is_red = (t37 >= 34U);
        const int red_s = is_red ? (int{t37} - 34) : 0;
        const float p_any = std::clamp(dealin.deal_in_prob[face], 0.0F, 1.0F);
        if (p_any <= 0.0F) {
            u_cand[k] = u_cont;
            u_mean += double{u_cand[k]};
            continue;
        }
        any_nonzero_di = true;
        float p_sum = 0.0F;
        float u_di_acc = 0.0F;
        for (int rel = 0; rel < 3; ++rel) {
            const float pr = std::clamp(dealin.opp_ron_prob[face][rel], 0.0F, 1.0F);
            if (pr <= 0.0F) {
                continue;
            }
            const int di_w = (seat + rel + 1) & 3;
            const float raw_pts =
                is_red ? dealin.opp_ron_pts_red5[red_s][rel] : dealin.opp_ron_pts[face][rel];
            const auto pay = static_cast<std::int64_t>(std::llround(raw_pts)) +
                300 * static_cast<std::int64_t>(m.honba);
            std::array<std::int32_t, 4> s_di = m.scores4;
            s_di[static_cast<std::size_t>(seat)] =
                static_cast<std::int32_t>(std::int64_t{s_di[static_cast<std::size_t>(seat)]} - pay);
            s_di[static_cast<std::size_t>(di_w)] = static_cast<std::int32_t>(
                std::int64_t{s_di[static_cast<std::size_t>(di_w)]} + pay +
                1000 * static_cast<std::int64_t>(m.kyotaku)
            );
            const bool di_ends =
                oorasu_game_ends(cfg, s_di, m.init_wind4, int{m.round_num}, dlr, di_w == dlr);
            float u_di_r = 0.0F;
            if (di_ends) {
                u_di_r = rank_util(oorasu_rank_of_seat(s_di, m.init_wind4, seat));
            } else {
                V71KyokuState st_di = st_cur;
                st_di.scores = s_di;
                st_di.kyotaku = 0U;
                if (di_w == dlr) {
                    st_di.honba = static_cast<std::uint8_t>(std::min<int>(255, int{m.honba} + 1));
                } else {
                    st_di.grand_kyoku = static_cast<std::uint8_t>(
                        std::min<int>(15, static_cast<int>(m.round_num) + 1)
                    );
                    st_di.honba = 0U;
                }
                u_di_r = p4_util(lookup_p4(st_di, seat));
            }
            p_sum += pr;
            u_di_acc += pr * u_di_r;
        }
        const float u_di_avg = (p_sum > 0.0F) ? (u_di_acc / p_sum) : u_cont;
        u_cand[k] = p_any * u_di_avg + (1.0F - p_any) * u_cont;
        u_mean += double{u_cand[k]};
    }
    if (!any_nonzero_di) {
        return false;
    }
    const auto mean_u = static_cast<float>(u_mean / static_cast<double>(lc));

    // Exact God-Equation log-prior tilt: log_softmax(prior)[k] + (u_cand[k] - mean_u) / tau.
    float max_z = -std::numeric_limits<float>::infinity();
    for (std::size_t k = 0U; k < lc; ++k) {
        if (std::isfinite(logits[k])) {
            max_z = std::max(max_z, logits[k]);
        }
    }
    if (!std::isfinite(max_z)) {
        return false;
    }
    double sum_e = 0.0;
    for (std::size_t k = 0U; k < lc; ++k) {
        if (std::isfinite(logits[k])) {
            sum_e += std::exp(double{logits[k] - max_z});
        }
    }
    const float lse = max_z + static_cast<float>(std::log(std::max(sum_e, 1.0e-30)));
    for (std::size_t k = 0U; k < lc; ++k) {
        if (std::isfinite(logits[k])) {
            logits[k] = (logits[k] - lse) + (u_cand[k] - mean_u) / tau;
        }
    }
    return true;
}

}  // namespace hydra3::v71
