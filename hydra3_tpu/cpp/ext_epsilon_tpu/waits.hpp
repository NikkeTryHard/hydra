#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct EpsWaitProjection {
    double rw_s = 0.0;
    double re_s = 0.0;
    double ru_s = 0.0;
    double rp_s = 0.0;
    double tw_s = 0.0;
    double te_s = 0.0;
    double tu_s = 0.0;
    double tp_s = 0.0;
    double rw_d = 0.0;
    double re_d = 0.0;
    double ru_d = 0.0;
    double rp_d = 0.0;
    double tw_d = 0.0;
    double te_d = 0.0;
    double tu_d = 0.0;
    double tp_d = 0.0;
    int live_dama_ron = 0;
    int live_dama_tsumo = 0;
    u8 wait_cls[34] = {};
};

// WaitProjection + wait_class + live_dama_plain_yaku
inline EpsWaitProjection eps_project_waits(
    const EpsParsedState& ps,
    const mahcu::Tables& tables,
    const u8* h34,
    u8 red_mask,
    const u16* tr_melds,
    int total_m,
    u64 waits_mask,
    bool menzen,
    bool declares,
    int trans_riichi,
    int stance,
    const i8* dora_i8
) noexcept {
    EpsWaitProjection wp{};
    auto& rw_s = wp.rw_s;
    auto& re_s = wp.re_s;
    auto& ru_s = wp.ru_s;
    auto& rp_s = wp.rp_s;
    auto& tw_s = wp.tw_s;
    auto& te_s = wp.te_s;
    auto& tu_s = wp.tu_s;
    auto& tp_s = wp.tp_s;
    auto& rw_d = wp.rw_d;
    auto& re_d = wp.re_d;
    auto& ru_d = wp.ru_d;
    auto& rp_d = wp.rp_d;
    auto& tw_d = wp.tw_d;
    auto& te_d = wp.te_d;
    auto& tu_d = wp.tu_d;
    auto& tp_d = wp.tp_d;
    auto& live_dama_ron = wp.live_dama_ron;
    auto& live_dama_tsumo = wp.live_dama_tsumo;
    auto& wait_cls = wp.wait_cls;
    if (waits_mask != 0ULL) {
        i8 tr_h37[37];
        hand34_to_h37_with_red(h34, red_mask, tr_h37);
        const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
        const int prev_wind = static_cast<int>(ps.round_wind);
        u64 wm = waits_mask;
        while (wm != 0ULL) {
            const int f = std::countr_zero(wm);
            wm &= (wm - 1ULL);
            const int s5 = suit_of_five(f);
            const int aka_cp =
                (s5 >= 0 && ((ps.unseen_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U) ? 1 : 0;
            const int pln_cp = static_cast<int>(ps.unseen[f]) - aka_cp;

            const mahcu::YakuValue y_ron = mahcu::yaku_evaluate(
                tables,
                tr_h37,
                tr_melds,
                total_m,
                f,
                false,
                true,
                prev_wind,
                seat_wind,
                dora_i8,
                true,
                nullptr,
                false
            );
            const mahcu::YakuValue y_tsu = mahcu::yaku_evaluate(
                tables,
                tr_h37,
                tr_melds,
                total_m,
                f,
                false,
                false,
                prev_wind,
                seat_wind,
                dora_i8,
                true,
                nullptr,
                false
            );

            auto score_of = [&](const mahcu::YakuValue& yv,
                                int st_riichi,
                                int add_aka,
                                int& out_han) noexcept -> int {
                if (yv.has_yaku && yv.fu == 0) {
                    out_han = 0;
                    return 8000 * yv.fan;
                }
                const bool ok = yv.has_yaku || (st_riichi > 0 && menzen);
                if (!ok) {
                    out_han = 0;
                    return 0;
                }
                const int h = yv.fan + (menzen ? st_riichi : 0) + add_aka;
                out_han = h;
                return eps_normal_base(h, yv.fu);
            };

            int h_d_ron = 0;
            int h_d_tsu = 0;
            int h_s_ron = 0;
            int h_s_tsu = 0;
            int h_tmp = 0;
            const int b_d_ron_p = score_of(y_ron, 0, 0, h_d_ron);
            const int b_d_tsu_p = score_of(y_tsu, 0, 0, h_d_tsu);
            if (b_d_ron_p > 0) {
                live_dama_ron += static_cast<int>(ps.unseen[f]);
            }
            if (b_d_tsu_p > 0) {
                live_dama_tsumo += static_cast<int>(ps.unseen[f]);
            }

            const int b_s_ron_p = (stance != 0) ? score_of(y_ron, trans_riichi, 0, h_s_ron)
                                                : (h_s_ron = h_d_ron, b_d_ron_p);
            const int b_s_tsu_p = (stance != 0) ? score_of(y_tsu, trans_riichi, 0, h_s_tsu)
                                                : (h_s_tsu = h_d_tsu, b_d_tsu_p);

            const int wc = (b_s_ron_p > 0)
                ? ((h_s_ron == 0 || h_s_ron >= 6) ? 4 : ((h_s_ron >= 3) ? 3 : 2))
                : ((b_s_tsu_p > 0) ? 1 : 0);
            wait_cls[f] = static_cast<u8>(wc);

            if (pln_cp > 0) {
                eps_accum_wait_outcome(
                    ps,
                    b_s_ron_p,
                    false,
                    declares,
                    pln_cp,
                    rw_s,
                    re_s,
                    ru_s,
                    rp_s
                );
                eps_accum_wait_outcome(
                    ps,
                    b_s_tsu_p,
                    true,
                    declares,
                    pln_cp,
                    tw_s,
                    te_s,
                    tu_s,
                    tp_s
                );
                if (declares) {
                    eps_accum_wait_outcome(
                        ps,
                        b_d_ron_p,
                        false,
                        false,
                        pln_cp,
                        rw_d,
                        re_d,
                        ru_d,
                        rp_d
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_d_tsu_p,
                        true,
                        false,
                        pln_cp,
                        tw_d,
                        te_d,
                        tu_d,
                        tp_d
                    );
                }
            }
            if (aka_cp > 0) {
                const int b_s_ron_a = score_of(y_ron, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                const int b_s_tsu_a = score_of(y_tsu, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                eps_accum_wait_outcome(
                    ps,
                    b_s_ron_a,
                    false,
                    declares,
                    aka_cp,
                    rw_s,
                    re_s,
                    ru_s,
                    rp_s
                );
                eps_accum_wait_outcome(
                    ps,
                    b_s_tsu_a,
                    true,
                    declares,
                    aka_cp,
                    tw_s,
                    te_s,
                    tu_s,
                    tp_s
                );
                if (declares) {
                    const int b_d_ron_a = score_of(y_ron, 0, 1, h_tmp);
                    const int b_d_tsu_a = score_of(y_tsu, 0, 1, h_tmp);
                    eps_accum_wait_outcome(
                        ps,
                        b_d_ron_a,
                        false,
                        false,
                        aka_cp,
                        rw_d,
                        re_d,
                        ru_d,
                        rp_d
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_d_tsu_a,
                        true,
                        false,
                        aka_cp,
                        tw_d,
                        te_d,
                        tu_d,
                        tp_d
                    );
                }
            }
        }
    }
    return wp;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
