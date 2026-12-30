#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave146f_tv_capture_guards(const std::string& tables_dir) {
    // 2. All negative C++ guards (std::invalid_argument / std::logic_error).
    {
        MahCuTpuPool p_unp(
            tables_dir,
            16,
            1,
            2,
            0x146F9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kWireVersionV72,
            false
        );
        p_unp.reset_cohort(0, true, true);

        TvPendingStore pend_pk;
        TvPendingStore pend_unp;
        pend_pk.init(16, kMaxEventsV72, true, false);
        pend_unp.init(16, kMaxEventsV72, false, false);
        TvRingStore r_pk;
        TvRingStore r_unp;
        r_pk.init(16, kMaxEventsV72, true, false);
        r_unp.init(16, kMaxEventsV72, false, false);

        // Guard 1: packed bind_pending_pool missing tok_tile_u32 / tok_meta_u16.
        TvHostRingBridge br_guard;
        TvPendingPoolPointers bad_pend = pend_pk.ptrs();
        bad_pend.tok_tile_u32 = nullptr;
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_pending_pool(bad_pend);
                },
                "TEST 44 guard1 packed bind_pending_pool null tok_tile"
            )) {
            return false;
        }

        // Guard 2: bind_verified_rings with v_ring.packed_tok_pub != u_ring.packed_tok_pub.
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_verified_rings(r_pk.ptrs(), r_unp.ptrs());
                },
                "TEST 44 guard2 v_ring vs u_ring packed mismatch"
            )) {
            return false;
        }

        // Guard 3: bind_verified_rings packed mismatch with bound pending pool (and vice versa).
        br_guard.bind_pending_pool(pend_pk.ptrs());
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_verified_rings(r_unp.ptrs(), r_unp.ptrs());
                },
                "TEST 44 guard3a rings vs bound pending pool packed mismatch"
            )) {
            return false;
        }
        TvHostRingBridge br_rings_first;
        br_rings_first.bind_verified_rings(r_pk.ptrs(), r_pk.ptrs());
        if (!br_rings_first.is_packed_tok_pub() ||
            !expect_throws<std::invalid_argument>(
                [&]() {
                    br_rings_first.bind_pending_pool(pend_unp.ptrs());
                },
                "TEST 44 guard3b pending pool vs bound rings packed mismatch"
            )) {
            return false;
        }

        // Guard 4: capture_uniform_direct packed pending pool with unpacked MahCuTpuPool.
        std::vector<i32> ch16(16, 0);
        std::vector<i32> free16(16, 0);
        std::vector<i32> g16(16, 0);
        std::vector<i32> s16(16, 0);
        TvDirectCaptureArgs bad_cap{};
        bad_cap.cohort = 0;
        bad_cap.c_tv = 0.5F;
        bad_cap.p_calib = 0.5F;
        bad_cap.crn_group = 1;
        bad_cap.total_lanes = 16;
        bad_cap.step_seed = 1ULL;
        bad_cap.ch_local = ch16.data();
        bad_cap.free_slots = free16.data();
        bad_cap.n_free_avail = 16;
        bad_cap.out_gids = g16.data();
        bad_cap.out_used_slots = s16.data();
        bad_cap.out_cap = 16;
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    (void)br_guard.capture_uniform_direct(p_unp, bad_cap);
                },
                "TEST 44 guard4 packed pending pool vs unpacked MahCuTpuPool"
            )) {
            return false;
        }

        // Guard 5: select_tv_capture_into packed outputs on unpacked MahCuTpuPool + unbound commit.
        std::vector<u32> tile16(static_cast<std::size_t>(16 * kTokTileU32Words), 0U);
        TvCaptureParams prm{};
        prm.c_tv = 0.5F;
        prm.p_calib = 0.5F;
        prm.crn_group = 1;
        prm.total_lanes = 16;
        prm.step_seed = 1ULL;
        TvCaptureOutBufs out_bad{};
        out_bad.capacity = 16;
        out_bad.out_game_id = g16.data();
        out_bad.out_tok_tile_u32 = tile16.data();
        std::vector<i8> r4_1(4, 0);
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_unp.select_tv_capture_into(0, prm, out_bad);
                },
                "TEST 44 guard5a select_tv_capture_into packed out on unpacked pool"
            ) ||
            !expect_throws<std::logic_error>(
                [&]() {
                    (void)br_guard
                        .commit_slots_direct(free16.data(), nullptr, 1, false, r4_1.data(), 0);
                },
                "TEST 44 guard5b commit_slots_direct without bound rings"
            )) {
            return false;
        }
    }
    return true;
}

bool test_wave146f_packed_tv_bridge(const std::string& tables_dir) {
    auto verify_ring_parity =
        [](const TvRingStore& unp, const TvRingStore& pk, const char* tag) -> bool {
        if (unp.cap != pk.cap || unp.mev != pk.mev || unp.priv_extra != pk.priv_extra ||
            unp.events != pk.events || unp.event_lens != pk.event_lens ||
            unp.ch_desc != pk.ch_desc || unp.ret != pk.ret || unp.rk4 != pk.rk4 ||
            unp.seat != pk.seat || unp.rank4 != pk.rank4 || unp.weight != pk.weight ||
            unp.u4 != pk.u4 || unp.tok_ext != pk.tok_ext) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 %s]: verified ring metadata/payload mismatch\n",
                tag
            );
            return false;
        }
        u16 dec[kTpuTokenFloatsV72];
        for (int i = 0; i < pk.cap; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                pk.tok_tile.data() + iu * static_cast<std::size_t>(kTokTileU32Words),
                pk.tok_meta.data() + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                dec,
                false
            );
            if (std::memcmp(
                    dec,
                    unp.tok_pub.data() + iu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 44 %s]: tok_pub unpack mismatch at %d\n", tag, i);
                return false;
            }
        }
        return true;
    };

    // 1. Packed-to-packed TvHostRingBridge 0-bit parity on BOTH wire_version=6 and wire_version=8.
    constexpr int kB = 64;

    const std::array<int, 2> wire_versions = {kWireVersionV72, kTpuWireVersionV8};

    const float mu_table[3 * 4] = {
        0.75F,
        5.0F / 12.0F,
        -1.0F / 12.0F,
        -13.0F / 12.0F,
        1.00F,
        0.25F,
        -0.25F,
        -1.00F,
        0.60F,
        0.30F,
        0.00F,
        -0.90F,
    };

    std::vector<i32> u4_seat_prof(static_cast<std::size_t>(kB) * 4U, 0);

    for (int g = 0; g < kB; ++g) {
        for (int s = 0; s < 4; ++s) {
            u4_seat_prof[static_cast<std::size_t>(g * 4 + s)] = (g + s) % 3;
        }
    }

    int total_v6_cap = 0;

    int total_v8_cap = 0;

    for (const int wv : wire_versions) {
        const bool has_ext = wire_has_tok_ext(wv);
        const int mev = max_events_for_wire(wv);
        const u64 seed = 0x146F0000ULL + static_cast<u64>(wv) * 97ULL;
        MahCuTpuPool p_ref(tables_dir, kB, 1, 4, seed, 0, 16, true, 1, true, false, wv, false);
        MahCuTpuPool p_pk(tables_dir, kB, 1, 4, seed, 0, 16, true, 1, true, false, wv, true);
        p_ref.reset_cohort(0, true, true);
        p_pk.reset_cohort(0, true, true);

        // Advance 2 ticks so rivers, melds, and v8 tok_ext have rich non-zero features.
        std::vector<i32> warm_acts(kB, 0);
        for (int w = 0; w < 2; ++w) {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                warm_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((w + g) % std::min(lc, 32))] : 0;
            }
            p_ref.step_and_encode(0, warm_acts.data(), true, true, true);
            p_pk.step_and_encode(0, warm_acts.data(), true, true, true);
        }

        // 1a. Verify -1 exhaustion returns cleanly with ZERO partial mutations, then grow+rebind.
        TvPendingStore pend_pk;
        TvPendingStore pend_unp;
        pend_pk.init(64, mev, true, has_ext, 0xA5U);
        TvPendingStore pend_pk_snap = pend_pk;
        pend_unp.init(256, mev, false, has_ext, 0U);

        TvRingStore v_pk;
        TvRingStore u_pk;
        TvRingStore v_unp;
        TvRingStore u_unp;
        constexpr int kVCap = 24;
        constexpr int kUCap = 16;
        v_pk.init(kVCap, mev, true, has_ext);
        u_pk.init(kUCap, mev, true, has_ext);
        v_unp.init(kVCap, mev, false, has_ext);
        u_unp.init(kUCap, mev, false, has_ext);

        TvHostRingBridge br_pk;
        TvHostRingBridge br_unp;
        if (br_pk.is_packed_tok_pub() || br_unp.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44]: unbound bridge reported is_packed_tok_pub=true\n");
            return false;
        }
        br_pk.bind_pending_pool(pend_pk.ptrs());
        br_pk.bind_verified_rings(v_pk.ptrs(), u_pk.ptrs());
        br_unp.bind_pending_pool(pend_unp.ptrs());
        br_unp.bind_verified_rings(v_unp.ptrs(), u_unp.ptrs());
        if (!br_pk.is_packed_tok_pub() || br_unp.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44]: is_packed_tok_pub() state mismatch\n");
            return false;
        }

        std::vector<i32> ch_local(kB, 0);
        {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                ch_local[static_cast<std::size_t>(g)] = (lc > 0) ? (g % std::min(lc, 32)) : 0;
            }
        }
        std::vector<i32> tiny_free = {3};
        std::vector<i32> out_gids_pk(kB, -1);
        std::vector<i32> out_slots_pk(kB, -1);
        TvDirectCaptureArgs exh_args{};
        exh_args.cohort = 0;
        exh_args.c_tv = 0.50F;
        exh_args.p_calib = 0.50F;
        exh_args.crn_group = 1;
        exh_args.total_lanes = kB;
        exh_args.step_seed = 0x146F1000ULL + static_cast<u64>(wv);
        exh_args.ch_local = ch_local.data();
        exh_args.free_slots = tiny_free.data();
        exh_args.n_free_avail = 1;
        exh_args.out_gids = out_gids_pk.data();
        exh_args.out_used_slots = out_slots_pk.data();
        exh_args.out_cap = kB;
        exh_args.u4_seat_prof = u4_seat_prof.data();
        exh_args.mu_u4_table = mu_table;
        exh_args.mu_k = 3;
        const int exh_rc = br_pk.capture_uniform_direct(p_pk, exh_args);
        if (exh_rc != -1 || pend_pk.tok_tile != pend_pk_snap.tok_tile ||
            pend_pk.tok_meta != pend_pk_snap.tok_meta ||
            pend_pk.priv_extra != pend_pk_snap.priv_extra ||
            pend_pk.events != pend_pk_snap.events ||
            pend_pk.event_lens != pend_pk_snap.event_lens ||
            pend_pk.ch_desc != pend_pk_snap.ch_desc || pend_pk.seat != pend_pk_snap.seat ||
            pend_pk.weight != pend_pk_snap.weight || pend_pk.u4 != pend_pk_snap.u4 ||
            pend_pk.tok_ext != pend_pk_snap.tok_ext) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 wv=%d]: exhaustion rc=%d or mutated pending pool!\n",
                wv,
                exh_rc
            );
            return false;
        }

        // Grow + rebind pending pool cleanly to 256 slots (zero-initialized).
        pend_pk.init(64, mev, true, has_ext, 0U);
        pend_pk.grow(256);
        br_pk.bind_pending_pool(pend_pk.ptrs());
        if (br_pk.pool_cap() != 256 || !br_pk.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: grow+rebind failed\n", wv);
            return false;
        }

        // 1b. Run 6 steps capturing into both bridges + comparing vs select_tv_uniform_into.
        std::vector<i32> free_slots(256);
        for (int i = 0; i < 256; ++i) {
            free_slots[static_cast<std::size_t>(i)] = i;
        }
        int free_head = 0;
        std::vector<i32> all_slots;
        std::vector<i32> out_gids_unp(kB, -1);
        std::vector<i32> out_slots_unp(kB, -1);
        std::vector<i32> step_acts(kB, 0);

        std::vector<i32> sel_gid(kB, -1);
        std::vector<u32> sel_tile(static_cast<std::size_t>(kB * kTokTileU32Words), 0U);
        std::vector<u16> sel_meta(static_cast<std::size_t>(kB * kTokMetaU16Elems), 0U);
        std::vector<u16> sel_priv(static_cast<std::size_t>(kB * 39 * 16), 0U);
        std::vector<u32> sel_ev(static_cast<std::size_t>(kB * mev), 0U);
        std::vector<i32> sel_el(kB, 0);
        std::vector<i8> sel_desc(static_cast<std::size_t>(kB * 16), 0);
        std::vector<i8> sel_seat(kB, 0);
        std::vector<float> sel_w(kB, 0.0F);
        std::vector<u16> sel_ext(
            has_ext ? static_cast<std::size_t>(kB * kTpuTokExtFloatsV73) : 0U,
            0U
        );

        for (int step = 0; step < 6; ++step) {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                const int ch = (lc > 0) ? ((step * 3 + g) % std::min(lc, 32)) : 0;
                ch_local[static_cast<std::size_t>(g)] = ch;
                step_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ch] : 0;
            }
            const u64 sseed = 0x146F2000ULL + static_cast<u64>(wv * 100 + step);
            TvDirectCaptureArgs ca_pk{};
            ca_pk.cohort = 0;
            ca_pk.c_tv = 0.25F;
            ca_pk.p_calib = 0.25F;
            ca_pk.crn_group = 1;
            ca_pk.total_lanes = kB;
            ca_pk.step_seed = sseed;
            ca_pk.ch_local = ch_local.data();
            ca_pk.free_slots = free_slots.data() + free_head;
            ca_pk.n_free_avail = 256 - free_head;
            ca_pk.out_gids = out_gids_pk.data();
            ca_pk.out_used_slots = out_slots_pk.data();
            ca_pk.out_cap = kB;
            ca_pk.u4_seat_prof = u4_seat_prof.data();
            ca_pk.mu_u4_table = mu_table;
            ca_pk.mu_k = 3;
            TvDirectCaptureArgs ca_unp = ca_pk;
            ca_unp.out_gids = out_gids_unp.data();
            ca_unp.out_used_slots = out_slots_unp.data();

            const int n_pk = br_pk.capture_uniform_direct(p_pk, ca_pk);
            const int n_unp = br_unp.capture_uniform_direct(p_ref, ca_unp);

            TvCaptureParams sp_prm{};
            sp_prm.c_tv = 0.25F;
            sp_prm.p_calib = 0.25F;
            sp_prm.crn_group = 1;
            sp_prm.total_lanes = kB;
            sp_prm.step_seed = sseed;
            TvCaptureOutBufs sp_out{};
            sp_out.capacity = kB;
            sp_out.out_game_id = sel_gid.data();
            sp_out.ch_local = ch_local.data();
            sp_out.out_tok_tile_u32 = sel_tile.data();
            sp_out.out_tok_meta_u16 = sel_meta.data();
            sp_out.out_priv_extra = sel_priv.data();
            sp_out.out_events = sel_ev.data();
            sp_out.out_event_lens = sel_el.data();
            sp_out.out_ch_desc = sel_desc.data();
            sp_out.out_seat_i8 = sel_seat.data();
            sp_out.out_weight = sel_w.data();
            sp_out.out_tok_ext = has_ext ? sel_ext.data() : nullptr;
            const int n_sel = p_pk.select_tv_uniform_into(0, sp_prm, sp_out);

            if (n_pk != n_unp || n_pk != n_sel || n_pk < 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 44 wv=%d step=%d]: count mismatch pk=%d unp=%d sel=%d\n",
                    wv,
                    step,
                    n_pk,
                    n_unp,
                    n_sel
                );
                return false;
            }
            u16 dec[kTpuTokenFloatsV72];
            for (int k = 0; k < n_pk; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                const auto su = static_cast<std::size_t>(out_slots_pk[ku]);
                if (out_gids_pk[ku] != out_gids_unp[ku] || out_gids_pk[ku] != sel_gid[ku] ||
                    out_slots_pk[ku] != out_slots_unp[ku]) {
                    std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: gid/slot mismatch\n", wv);
                    return false;
                }
                if (std::memcmp(
                        pend_pk.tok_tile.data() + su * static_cast<std::size_t>(kTokTileU32Words),
                        sel_tile.data() + ku * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.tok_meta.data() + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        sel_meta.data() + ku * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.priv_extra.data() + su * 39U * 16U,
                        sel_priv.data() + ku * 39U * 16U,
                        39U * 16U * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.events.data() + su * static_cast<std::size_t>(mev),
                        sel_ev.data() + ku * static_cast<std::size_t>(mev),
                        static_cast<std::size_t>(mev) * sizeof(u32)
                    ) != 0 ||
                    pend_pk.event_lens[su] != sel_el[ku] ||
                    std::memcmp(
                        pend_pk.ch_desc.data() + su * 16U,
                        sel_desc.data() + ku * 16U,
                        16U
                    ) != 0 ||
                    pend_pk.seat[su] != sel_seat[ku] || pend_pk.weight[su] != sel_w[ku] ||
                    (has_ext &&
                     std::memcmp(
                         pend_pk.tok_ext.data() +
                             su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                         sel_ext.data() + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                         static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                     ) != 0)) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 44 wv=%d]: bridge vs select_tv_uniform_into mismatch\n",
                        wv
                    );
                    return false;
                }
                unpack_actor_tokens_v72_packed_ref(
                    pend_pk.tok_tile.data() + su * static_cast<std::size_t>(kTokTileU32Words),
                    pend_pk.tok_meta.data() + su * static_cast<std::size_t>(kTokMetaU16Elems),
                    dec,
                    false
                );
                if (std::memcmp(
                        dec,
                        pend_unp.tok_pub.data() + su * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.u4.data() + su * 4U,
                        pend_unp.u4.data() + su * 4U,
                        4U * sizeof(float)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 44 wv=%d]: packed vs unpacked pending pool mismatch\n",
                        wv
                    );
                    return false;
                }
                all_slots.push_back(out_slots_pk[ku]);
            }
            free_head += n_pk;
            p_ref.step_and_encode(0, step_acts.data(), true, true, true);
            p_pk.step_and_encode(0, step_acts.data(), true, true, true);
        }

        const int n_all = static_cast<int>(all_slots.size());
        if (n_all <= kVCap) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 wv=%d]: expected >%d captures for wrap-around, got %d\n",
                wv,
                kVCap,
                n_all
            );
            return false;
        }
        if (wv == kWireVersionV72) {
            total_v6_cap = n_all;
        } else {
            total_v8_cap = n_all;
        }

        std::vector<i8> r4_all(static_cast<std::size_t>(n_all) * 4U, 0);
        for (int k = 0; k < n_all; ++k) {
            for (int p = 0; p < 4; ++p) {
                r4_all[static_cast<std::size_t>(k * 4 + p)] = static_cast<i8>((p + k) & 3);
            }
        }

        // 1c. Commit to v_ring with wrap-around (n_all > kVCap, dst_start_ptr = 17).
        const int wv_pk =
            br_pk.commit_slots_direct(all_slots.data(), nullptr, n_all, false, r4_all.data(), 17);
        const int wv_unp =
            br_unp.commit_slots_direct(all_slots.data(), nullptr, n_all, false, r4_all.data(), 17);
        if (wv_pk != kVCap || wv_unp != kVCap || !verify_ring_parity(v_unp, v_pk, "v_ring_wrap")) {
            return false;
        }

        // 1d. Commit 12 rows to u_ring using explicit non-sequential dst_indices.
        constexpr int kNU = 12;
        const std::array<i32, kNU> u_dst = {15, 2, 11, 0, 9, 4, 14, 7, 1, 13, 6, 3};
        const int wu_pk =
            br_pk.commit_slots_direct(all_slots.data(), u_dst.data(), kNU, true, r4_all.data(), -1);
        const int wu_unp =
            br_unp
                .commit_slots_direct(all_slots.data(), u_dst.data(), kNU, true, r4_all.data(), -1);
        if (wu_pk != kNU || wu_unp != kNU || !verify_ring_parity(u_unp, u_pk, "u_ring_explicit")) {
            return false;
        }

        br_pk.unbind();
        if (br_pk.is_pool_bound() || br_pk.is_rings_bound() || br_pk.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: unbind did not reset bridge state\n", wv);
            return false;
        }
    }
    if (!verify_wave146f_tv_capture_guards(tables_dir)) {
        return false;
    }

    std::printf(
        "[TEST 44] Wave-146F native packed TvHostRingBridge + AVX-512 256B copy OK: "
        "v6(cap=%d,0-bit) v8(cap=%d,0-bit) + exhaustion-retry + wrap/explicit/u4_prof + 5 guards\n",
        total_v6_cap,
        total_v8_cap
    );
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
