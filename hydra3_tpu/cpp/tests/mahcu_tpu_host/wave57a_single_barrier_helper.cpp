#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave57a_tv_bridge(
    MahCuTpuPool& p_ref,
    int B36,
    std::size_t bu36,
    std::size_t evu36,
    std::vector<u8>& hero_mask,
    int& bridge_mm,
    int& bridge_sel_total
) {
    (void)p_ref;
    (void)B36;
    (void)bu36;
    (void)evu36;
    (void)hero_mask;
    (void)bridge_mm;
    (void)bridge_sel_total;
    {
        const CohortBuffers& bf = p_ref.buffers(0);
        std::vector<u8> tv_hmask(bu36, 1U);
        std::vector<i32> tv_ch_loc(bu36, 0);
        std::vector<float> tv_u4_act(bu36 * 4U, 0.0F);
        for (int g = 0; g < B36; ++g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            tv_hmask[gu] = ((g % 7) == 0) ? 0U : 1U;
            const int lc = std::max(1, std::min(bf.legal_counts.ptr[g], 32));
            tv_ch_loc[gu] = g % lc;
            tv_u4_act[gu * 4U + 0U] = 0.80F + 0.001F * static_cast<float>(g);
            tv_u4_act[gu * 4U + 1U] = 0.30F;
            tv_u4_act[gu * 4U + 2U] = -0.20F;
            tv_u4_act[gu * 4U + 3U] = -0.90F - 0.001F * static_cast<float>(g);
        }

        constexpr std::size_t kTokF = static_cast<std::size_t>(kTpuTokenFloatsV72);
        constexpr std::size_t kPrivF =
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
        constexpr std::size_t kExtF = static_cast<std::size_t>(kTpuTokExtFloatsV73);
        constexpr std::size_t kCfF = static_cast<std::size_t>(kTpuCandFeatColsV73);

        const float custom_u4[4] = {1.0F, 0.25F, -0.35F, -0.90F};
        TvHostRingBridge bridge(custom_u4);

        // Start with tiny pending pool (cap = 2) to force free-slot exhaustion (-1) retry!
        struct PoolStorage {
            int cap = 0;
            std::vector<u16> tok;
            std::vector<u16> priv;
            std::vector<u32> ev;
            std::vector<i32> el;
            std::vector<i8> desc;
            std::vector<i8> seat;
            std::vector<float> weight;
            std::vector<float> u4;
            std::vector<u16> ext;
            std::vector<u16> cf;

            void alloc(int c, std::size_t evu) {
                cap = c;
                const std::size_t cu = static_cast<std::size_t>(c);
                tok.assign(cu * kTokF, 0xA5A5U);
                priv.assign(cu * kPrivF, 0x5A5AU);
                ev.assign(cu * evu, 0xDEADBEEFU);
                el.assign(cu, -9);
                desc.assign(cu * 16U, -7);
                seat.assign(cu, -3);
                weight.assign(cu, -1.0F);
                u4.assign(cu * 4U, -2.0F);
                ext.assign(cu * kExtF, 0x3C3CU);
                cf.assign(cu * kCfF, 0xC3C3U);
            }

            TvPendingPoolPointers ptrs(int max_ev) {
                TvPendingPoolPointers p{};
                p.cap = cap;
                p.max_events = max_ev;
                p.tok_pub = tok.data();
                p.priv_extra = priv.data();
                p.events = ev.data();
                p.event_lens = el.data();
                p.ch_desc = desc.data();
                p.seat = seat.data();
                p.weight = weight.data();
                p.u4 = u4.data();
                p.tok_ext = ext.data();
                p.ch_cand_feat = cf.data();
                return p;
            }
        };

        struct RingStorage {
            int cap = 0;
            std::vector<u16> tok;
            std::vector<u16> priv;
            std::vector<u32> ev;
            std::vector<i32> el;
            std::vector<i8> desc;
            std::vector<float> ret;
            std::vector<float> rk4;
            std::vector<i8> seat;
            std::vector<i8> rank4;
            std::vector<float> weight;
            std::vector<float> u4;
            std::vector<u16> ext;
            std::vector<u16> cf;

            void alloc(int c, std::size_t evu) {
                cap = c;
                const std::size_t cu = static_cast<std::size_t>(c);
                tok.assign(cu * kTokF, 0U);
                priv.assign(cu * kPrivF, 0U);
                ev.assign(cu * evu, 0U);
                el.assign(cu, 0);
                desc.assign(cu * 16U, 0);
                ret.assign(cu, 0.0F);
                rk4.assign(cu * 16U, 0.0F);
                seat.assign(cu, 0);
                rank4.assign(cu * 4U, 0);
                weight.assign(cu, 0.0F);
                u4.assign(cu * 4U, 0.0F);
                ext.assign(cu * kExtF, 0U);
                cf.assign(cu * kCfF, 0U);
            }

            TvVerifiedRingPointers ptrs(int max_ev) {
                TvVerifiedRingPointers r{};
                r.cap = cap;
                r.max_events = max_ev;
                r.tok_pub = tok.data();
                r.priv_extra = priv.data();
                r.events = ev.data();
                r.event_lens = el.data();
                r.ch_desc = desc.data();
                r.ret = ret.data();
                r.rk4 = rk4.data();
                r.seat = seat.data();
                r.rank4 = rank4.data();
                r.weight = weight.data();
                r.u4 = u4.data();
                r.tok_ext = ext.data();
                r.ch_cand_feat = cf.data();
                return r;
            }
        };

        PoolStorage tiny_pool;
        tiny_pool.alloc(2, evu36);
        bridge.bind_pending_pool(tiny_pool.ptrs(kMaxEventsV73));

        const std::vector<i32> tiny_free = {1, 0};
        std::vector<i32> out_gids(bu36, -99);
        std::vector<i32> out_slots(bu36, -99);
        const u64 tv_seed = 0x57B1D9E001234567ULL;

        TvDirectCaptureArgs tiny_args{};
        tiny_args.cohort = 0;
        tiny_args.c_tv = 0.45F;
        tiny_args.p_calib = 0.40F;
        tiny_args.crn_group = 4;
        tiny_args.total_lanes = B36 * 2;
        tiny_args.step_seed = tv_seed;
        tiny_args.hero_mask = tv_hmask.data();
        tiny_args.ch_local = tv_ch_loc.data();
        tiny_args.u4_act = tv_u4_act.data();
        tiny_args.free_slots = tiny_free.data();
        tiny_args.n_free_avail = 2;
        tiny_args.out_gids = out_gids.data();
        tiny_args.out_used_slots = out_slots.data();
        tiny_args.out_cap = B36;
        tiny_args.uniform_train = true;

        const int rc_exhaust = bridge.capture_uniform_direct(p_ref, tiny_args);
        // Must return -1 with ZERO mutations to tiny_pool or out_gids/out_slots!
        if (rc_exhaust != -1 || out_gids[0] != -99 || out_slots[0] != -99 ||
            tiny_pool.el[0] != -9 || tiny_pool.el[1] != -9) {
            ++bridge_mm;
        }

        // Grow pending pool to 256, rebind, and retry with the EXACT same seed!
        PoolStorage big_pool;
        big_pool.alloc(256, evu36);
        bridge.bind_pending_pool(big_pool.ptrs(kMaxEventsV73));

        RingStorage v_ring;
        RingStorage u_ring;
        v_ring.alloc(24, evu36);
        u_ring.alloc(12, evu36);
        bridge
            .bind_verified_rings(v_ring.ptrs(kMaxEventsV73), u_ring.ptrs(kMaxEventsV73), custom_u4);

        // Reference scratch capture via select_tv_uniform_into
        std::vector<i32> ref_gid(bu36, -1);
        std::vector<u16> ref_tok(bu36 * kTokF, 0U);
        std::vector<u16> ref_priv(bu36 * kPrivF, 0U);
        std::vector<u32> ref_ev(bu36 * evu36, 0U);
        std::vector<i32> ref_el(bu36, -1);
        std::vector<i8> ref_desc(bu36 * 16U, 0);
        std::vector<i8> ref_seat(bu36, -1);
        std::vector<float> ref_w(bu36, -1.0F);
        std::vector<u16> ref_ext(bu36 * kExtF, 0U);
        std::vector<u16> ref_cf(bu36 * kCfF, 0U);

        TvCaptureOutBufs ref_out{};
        ref_out.capacity = B36;
        ref_out.out_game_id = ref_gid.data();
        ref_out.ch_local = tv_ch_loc.data();
        ref_out.out_tok_pub = ref_tok.data();
        ref_out.out_priv_extra = ref_priv.data();
        ref_out.out_events = ref_ev.data();
        ref_out.out_event_lens = ref_el.data();
        ref_out.out_ch_desc = ref_desc.data();
        ref_out.out_seat_i8 = ref_seat.data();
        ref_out.out_weight = ref_w.data();
        ref_out.out_tok_ext = ref_ext.data();
        ref_out.out_ch_cand_feat = ref_cf.data();

        TvCaptureParams ref_tp{};
        ref_tp.c_tv = 0.45F;
        ref_tp.p_calib = 0.40F;
        ref_tp.crn_group = 4;
        ref_tp.total_lanes = B36 * 2;
        ref_tp.step_seed = tv_seed;
        ref_tp.hero_mask = tv_hmask.data();
        ref_tp.uniform_train = true;
        const int ref_n_sel = p_ref.select_tv_uniform_into(0, ref_tp, ref_out);

        // Non-trivial scattered free slot list (reversed/strided) to verify indirect slot writes
        std::vector<i32> big_free(256, 0);
        for (int i = 0; i < 256; ++i) {
            big_free[static_cast<std::size_t>(i)] = (i * 37 + 11) & 255;
        }
        TvDirectCaptureArgs retry_args = tiny_args;
        retry_args.free_slots = big_free.data();
        retry_args.n_free_avail = 256;
        retry_args.pop_from_back = false;
        const int dir_n_sel = bridge.capture_uniform_direct(p_ref, retry_args);
        bridge_sel_total = dir_n_sel;

        if (dir_n_sel != ref_n_sel || dir_n_sel < 6) {
            ++bridge_mm;
        } else {
            for (int k = 0; k < dir_n_sel; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                const int g = ref_gid[ku];
                const std::size_t gu = static_cast<std::size_t>(g);
                const i32 sl = out_slots[ku];
                const std::size_t su = static_cast<std::size_t>(sl);
                if (out_gids[ku] != g || sl != big_free[ku] || big_pool.el[su] != ref_el[ku] ||
                    big_pool.seat[su] != ref_seat[ku] || big_pool.weight[su] != ref_w[ku] ||
                    std::memcmp(
                        big_pool.tok.data() + su * kTokF,
                        ref_tok.data() + ku * kTokF,
                        kTokF * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        big_pool.priv.data() + su * kPrivF,
                        ref_priv.data() + ku * kPrivF,
                        kPrivF * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        big_pool.ev.data() + su * evu36,
                        ref_ev.data() + ku * evu36,
                        evu36 * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(big_pool.desc.data() + su * 16U, ref_desc.data() + ku * 16U, 16U) !=
                        0 ||
                    std::memcmp(
                        big_pool.ext.data() + su * kExtF,
                        ref_ext.data() + ku * kExtF,
                        kExtF * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        big_pool.cf.data() + su * kCfF,
                        ref_cf.data() + ku * kCfF,
                        kCfF * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        big_pool.u4.data() + su * 4U,
                        tv_u4_act.data() + gu * 4U,
                        4U * sizeof(float)
                    ) != 0) {
                    ++bridge_mm;
                }
            }

            // Split selected rows into train (v_*) with wrap-around dst_start_ptr AND
            // calib (u_*) with explicit dst_indices, verifying 0-byte parity on every tensor!
            std::vector<i32> tr_src;
            std::vector<i32> tr_ref_k;
            std::vector<i8> tr_rk4;
            std::vector<i32> cal_src;
            std::vector<i32> cal_dst;
            std::vector<i32> cal_ref_k;
            std::vector<i8> cal_rk4;
            const i8 perms[4][4] = {{0, 1, 2, 3}, {2, 0, 3, 1}, {3, 2, 1, 0}, {1, 3, 0, 2}};

            for (int k = 0; k < dir_n_sel; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                const i8* perm = perms[k & 3];
                if ((k % 3) == 0 && static_cast<int>(cal_src.size()) < u_ring.cap) {
                    cal_src.push_back(out_slots[ku]);
                    cal_dst.push_back(u_ring.cap - 1 - static_cast<int>(cal_dst.size()));
                    cal_ref_k.push_back(k);
                    for (int p = 0; p < 4; ++p) {
                        cal_rk4.push_back(perm[p]);
                    }
                } else if (static_cast<int>(tr_src.size()) < 10) {
                    tr_src.push_back(out_slots[ku]);
                    tr_ref_k.push_back(k);
                    for (int p = 0; p < 4; ++p) {
                        tr_rk4.push_back(perm[p]);
                    }
                }
            }

            const int v_start = v_ring.cap - 3;  // forces wrap-around across ring boundary!
            const int n_v_wr = bridge.commit_slots_direct(
                tr_src.data(),
                nullptr,
                static_cast<int>(tr_src.size()),
                false,
                tr_rk4.data(),
                v_start
            );
            const int n_u_wr = bridge.commit_slots_direct(
                cal_src.data(),
                cal_dst.data(),
                static_cast<int>(cal_src.size()),
                true,
                cal_rk4.data(),
                -1
            );
            if (n_v_wr != static_cast<int>(tr_src.size()) ||
                n_u_wr != static_cast<int>(cal_src.size())) {
                ++bridge_mm;
            }

            auto verify_committed = [&](const RingStorage& rs,
                                        const std::vector<i32>& ref_ks,
                                        const std::vector<i8>& rk4s,
                                        const std::vector<i32>& dsts) {
                for (std::size_t i = 0; i < ref_ks.size(); ++i) {
                    const std::size_t ku = static_cast<std::size_t>(ref_ks[i]);
                    const std::size_t gu = static_cast<std::size_t>(ref_gid[ku]);
                    const std::size_t du = static_cast<std::size_t>(dsts[i]);
                    const int seat = static_cast<int>(ref_seat[ku]) & 3;
                    const i8* r4 = rk4s.data() + i * 4U;
                    float exp_rk4[16] = {};
                    for (int j = 0; j < 4; ++j) {
                        const int rel = static_cast<int>(r4[(seat + j) & 3]);
                        exp_rk4[j * 4 + rel] = 1.0F;
                    }
                    const float exp_ret = tv_u4_act[gu * 4U + static_cast<std::size_t>(r4[seat])];

                    if (rs.el[du] != ref_el[ku] || rs.seat[du] != ref_seat[ku] ||
                        rs.weight[du] != ref_w[ku] || rs.ret[du] != exp_ret ||
                        std::memcmp(rs.rank4.data() + du * 4U, r4, 4U) != 0 ||
                        std::memcmp(rs.rk4.data() + du * 16U, exp_rk4, sizeof(exp_rk4)) != 0 ||
                        std::memcmp(
                            rs.u4.data() + du * 4U,
                            tv_u4_act.data() + gu * 4U,
                            4U * sizeof(float)
                        ) != 0 ||
                        std::memcmp(
                            rs.tok.data() + du * kTokF,
                            ref_tok.data() + ku * kTokF,
                            kTokF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            rs.priv.data() + du * kPrivF,
                            ref_priv.data() + ku * kPrivF,
                            kPrivF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            rs.ev.data() + du * evu36,
                            ref_ev.data() + ku * evu36,
                            evu36 * sizeof(u32)
                        ) != 0 ||
                        std::memcmp(rs.desc.data() + du * 16U, ref_desc.data() + ku * 16U, 16U) !=
                            0 ||
                        std::memcmp(
                            rs.ext.data() + du * kExtF,
                            ref_ext.data() + ku * kExtF,
                            kExtF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            rs.cf.data() + du * kCfF,
                            ref_cf.data() + ku * kCfF,
                            kCfF * sizeof(u16)
                        ) != 0) {
                        ++bridge_mm;
                    }
                }
            };

            std::vector<i32> tr_dsts(tr_src.size(), 0);
            for (std::size_t i = 0; i < tr_src.size(); ++i) {
                tr_dsts[i] = (v_start + static_cast<int>(i)) % v_ring.cap;
            }
            verify_committed(v_ring, tr_ref_k, tr_rk4, tr_dsts);
            verify_committed(u_ring, cal_ref_k, cal_rk4, cal_dst);
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
