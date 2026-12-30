#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave145d_packed_wire_part2(
    const std::string& tables_dir,
    std::size_t& out_r1_ref_total,
    std::size_t& out_r1_pk_total,
    int& out_total_tv_captured
) {
    // 3. MahCuTpuPool packed_tok_pub=true vs false (wire_version=6, B=64, 20 steps, raw1_u32 split
    //    + TvHostRingBridge::capture_uniform_direct + raw_k staging + flat_part split + wire v8).
    constexpr int kB = 64;

    MahCuTpuPool p_ref(
        tables_dir,
        kB,
        2,
        4,
        0x145D4000ULL,
        0,
        16,
        true,
        1,
        true,
        false,
        kWireVersionV72,
        false
    );

    MahCuTpuPool p_pk(
        tables_dir,
        kB,
        2,
        4,
        0x145D4000ULL,
        0,
        16,
        true,
        1,
        true,
        false,
        kWireVersionV72,
        true
    );

    if (p_ref.packed_tok_pub() || !p_pk.packed_tok_pub()) {
        std::fprintf(stderr, "FAIL[TEST 43]: MahCuTpuPool packed_tok_pub() getter mismatch\n");
        return false;
    }

    p_ref.reset_cohort(0, true, true);

    p_pk.reset_cohort(0, true, true);

    p_ref.init_raw_k_staging(4, 1);

    p_pk.init_raw_k_staging(4, 1);

    const FlatRawKLayout& r1_ref = p_ref.buffers(0).raw1_layout;

    const FlatRawKLayout& r1_pk = p_pk.buffers(0).raw1_layout;

    const std::size_t r1_s_tail = r1_pk.split_tail_u32();

    if (!r1_pk.packed_tok_pub || r1_ref.packed_tok_pub || r1_pk.tok_meta_u16.start != 0U ||
        r1_pk.tok_meta_u16.end > r1_pk.priv_extra_u16.start ||
        r1_pk.priv_extra_u16.end > r1_s_tail || r1_pk.tok_tile_u32.start != r1_s_tail ||
        r1_pk.tok_tile_u32.end > r1_pk.events_u32.start ||
        r1_pk.b1_cd1_u8.start < r1_pk.legal_counts.end ||
        r1_pk.lean_total_words() > r1_pk.actor_seat.start ||
        r1_pk.tok_meta_u16.end * 7U > r1_ref.tok_pub_pad128_u16.end) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: raw1_layout split/lean/compression invariant failed "
            "(ref_tw=%zu pk_tw=%zu s_tail=%zu meta_end=%zu tile_start=%zu)\n",
            r1_ref.total_words,
            r1_pk.total_words,
            r1_s_tail,
            r1_pk.tok_meta_u16.end,
            r1_pk.tok_tile_u32.start
        );
        return false;
    }

    auto verify_raw_flat_parity = [](const u32* raw_ref,
                                     const FlatRawKLayout& Lr,
                                     const u32* raw_pk,
                                     const FlatRawKLayout& Lp,
                                     int n_rows,
                                     bool check_ext,
                                     const char* tag) -> bool {
        const std::size_t s_tail = Lp.split_tail_u32();
        const auto* bf16_pk = reinterpret_cast<const u16*>(raw_pk);
        const u32* tail_pk = raw_pk + s_tail;
        const auto* ref_tok = reinterpret_cast<const u16*>(raw_ref + Lr.tok_pub_pad128_u16.start);
        const std::size_t evu = static_cast<std::size_t>(Lr.max_events);
        const std::size_t meta_bf_off = Lp.tok_meta_u16.start * 2U;
        const std::size_t priv_bf_off = Lp.priv_extra_u16.start * 2U;
        const std::size_t ext_bf_off = Lp.tok_ext_u16.start * 2U;
        const std::size_t tile_t_off = Lp.tok_tile_u32.start - s_tail;
        const std::size_t ev_t_off = Lp.events_u32.start - s_tail;
        const std::size_t el_t_off = Lp.event_lens.start - s_tail;
        const std::size_t db_t_off = Lp.desc_bk.start - s_tail;
        const std::size_t lc_t_off = Lp.legal_counts.start - s_tail;
        const std::size_t b1_t_off = Lp.b1_cd1_u8.start - s_tail;
        const std::size_t b2w_t_off = Lp.b2_wait_u32.start - s_tail;
        const std::size_t b2d_t_off = Lp.b2_danger_u32.start - s_tail;
        const std::size_t seat_t_off = Lp.actor_seat.start - s_tail;

        u16 unpacked[kTpuTokenFloatsV72];
        for (int g = 0; g < n_rows; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            unpack_actor_tokens_v72_packed_ref(
                tail_pk + tile_t_off + gu * static_cast<std::size_t>(kTokTileU32Words),
                bf16_pk + meta_bf_off + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                unpacked,
                false
            );
            if (std::memcmp(
                    unpacked,
                    ref_tok + gu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_pub mismatch row=%d\n", tag, g);
                return false;
            }
            if (std::memcmp(
                    bf16_pk + priv_bf_off + gu * 39U * 16U,
                    reinterpret_cast<const u16*>(raw_ref + Lr.priv_extra_u16.start) +
                        gu * 39U * 16U,
                    39U * 16U * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: priv_extra mismatch row=%d\n", tag, g);
                return false;
            }
            if (check_ext &&
                std::memcmp(
                    bf16_pk + ext_bf_off + gu * static_cast<std::size_t>(kTpuTokExtFloatsV8),
                    reinterpret_cast<const u16*>(raw_ref + Lr.tok_ext_u16.start) +
                        gu * static_cast<std::size_t>(kTpuTokExtFloatsV8),
                    static_cast<std::size_t>(kTpuTokExtFloatsV8) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_ext mismatch row=%d\n", tag, g);
                return false;
            }
            if (std::memcmp(
                    tail_pk + ev_t_off + gu * evu,
                    raw_ref + Lr.events_u32.start + gu * evu,
                    evu * sizeof(u32)
                ) != 0 ||
                tail_pk[el_t_off + gu] != raw_ref[Lr.event_lens.start + gu] ||
                std::memcmp(
                    tail_pk + db_t_off + gu * 32U * 4U,
                    raw_ref + Lr.desc_bk.start + gu * 32U * 4U,
                    32U * 16U
                ) != 0 ||
                tail_pk[lc_t_off + gu] != raw_ref[Lr.legal_counts.start + gu] ||
                std::memcmp(
                    tail_pk + b1_t_off + gu * 37U,
                    raw_ref + Lr.b1_cd1_u8.start + gu * 37U,
                    4U * 37U
                ) != 0 ||
                std::memcmp(
                    tail_pk + b2w_t_off + gu * 6U,
                    raw_ref + Lr.b2_wait_u32.start + gu * 6U,
                    6U * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    tail_pk + b2d_t_off + gu * 6U,
                    raw_ref + Lr.b2_danger_u32.start + gu * 6U,
                    6U * sizeof(u32)
                ) != 0 ||
                tail_pk[seat_t_off + gu] != raw_ref[Lr.actor_seat.start + gu]) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tail fields mismatch row=%d\n", tag, g);
                return false;
            }
        }
        return true;
    };

    // Pending pools for TvHostRingBridge::capture_uniform_direct 0-bit parity.
    constexpr int kTvCap = 512;

    struct TvPoolStore {
        std::vector<u16> tok_pub;
        std::vector<u16> priv_extra;
        std::vector<u32> events;
        std::vector<i32> event_lens;
        std::vector<i8> ch_desc;
        std::vector<i8> seat;
        std::vector<float> weight;
        std::vector<float> u4;
        TvPendingPoolPointers ptrs{};

        void init(int cap, int mev) {
            const auto cu = static_cast<std::size_t>(cap);
            tok_pub.assign(cu * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            priv_extra.assign(cu * 39U * 16U, 0U);
            events.assign(cu * static_cast<std::size_t>(mev), 0U);
            event_lens.assign(cu, 0);
            ch_desc.assign(cu * 16U, 0);
            seat.assign(cu, 0);
            weight.assign(cu, 0.0F);
            u4.assign(cu * 4U, 0.0F);
            ptrs.cap = cap;
            ptrs.max_events = mev;
            ptrs.tok_pub = tok_pub.data();
            ptrs.priv_extra = priv_extra.data();
            ptrs.events = events.data();
            ptrs.event_lens = event_lens.data();
            ptrs.ch_desc = ch_desc.data();
            ptrs.seat = seat.data();
            ptrs.weight = weight.data();
            ptrs.u4 = u4.data();
        }
    };

    TvPoolStore store_ref;

    TvPoolStore store_pk;

    store_ref.init(kTvCap, kMaxEventsV72);

    store_pk.init(kTvCap, kMaxEventsV72);

    TvHostRingBridge tv_ref;

    TvHostRingBridge tv_pk;

    tv_ref.bind_pending_pool(store_ref.ptrs);

    tv_pk.bind_pending_pool(store_pk.ptrs);

    std::vector<i32> free_slots(static_cast<std::size_t>(kTvCap));

    for (int i = 0; i < kTvCap; ++i) {
        free_slots[static_cast<std::size_t>(i)] = i;
    }

    int free_head = 0;

    int total_tv_captured = 0;

    std::vector<i32> ch_local(kB, 0);

    std::vector<i32> step_acts(kB, 0);

    std::vector<i32> out_gids_ref(kB, -1);

    std::vector<i32> out_gids_pk(kB, -1);

    std::vector<i32> out_slots_ref(kB, -1);

    std::vector<i32> out_slots_pk(kB, -1);

    for (int step = 0; step < 20; ++step) {
        const auto& bfr = p_ref.buffers(0);
        const auto& bfp = p_pk.buffers(0);
        if (!verify_raw_flat_parity(
                bfr.raw1_u32.ptr,
                bfr.raw1_layout,
                bfp.raw1_u32.ptr,
                bfp.raw1_layout,
                kB,
                false,
                "pool_raw1"
            )) {
            return false;
        }
        if (std::memcmp(bfr.tv_weight_f32.ptr, bfp.tv_weight_f32.ptr, kB * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: step=%d tv_weight_f32 mismatch\n", step);
            return false;
        }
        for (int g = 0; g < kB; ++g) {
            const int lc = bfr.legal_counts.ptr[g];
            const int ch = (lc > 0) ? ((step * 5 + g) % std::min(lc, 32)) : 0;
            ch_local[static_cast<std::size_t>(g)] = ch;
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bfr.cand_action_id_bk.ptr[g * 32 + ch] : 0;
        }
        if (step < 4) {
            p_ref.stage_raw_tick(0, 0, step, 4, false);
            p_pk.stage_raw_tick(0, 0, step, 4, false);
        }
        const int n_free = kTvCap - free_head;
        if (n_free >= kB) {
            TvDirectCaptureArgs ca_r{};
            ca_r.cohort = 0;
            ca_r.c_tv = 0.20F;
            ca_r.p_calib = 0.20F;
            ca_r.crn_group = 1;
            ca_r.total_lanes = kB;
            ca_r.step_seed = 0x145D6000ULL + static_cast<u64>(step);
            ca_r.ch_local = ch_local.data();
            ca_r.free_slots = free_slots.data() + free_head;
            ca_r.n_free_avail = n_free;
            ca_r.out_gids = out_gids_ref.data();
            ca_r.out_used_slots = out_slots_ref.data();
            ca_r.out_cap = kB;
            TvDirectCaptureArgs ca_p = ca_r;
            ca_p.out_gids = out_gids_pk.data();
            ca_p.out_used_slots = out_slots_pk.data();
            const int nr = ((step & 1) == 0) ? tv_ref.capture_uniform_direct(p_ref, ca_r)
                                             : tv_ref.capture_direct(p_ref, ca_r);
            const int np = ((step & 1) == 0) ? tv_pk.capture_uniform_direct(p_pk, ca_p)
                                             : tv_pk.capture_direct(p_pk, ca_p);
            if (nr != np || nr < 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 43]: step=%d TV capture count mismatch nr=%d np=%d\n",
                    step,
                    nr,
                    np
                );
                return false;
            }
            if (nr > 0 &&
                (std::memcmp(
                     out_gids_ref.data(),
                     out_gids_pk.data(),
                     static_cast<std::size_t>(nr) * sizeof(i32)
                 ) != 0 ||
                 std::memcmp(
                     out_slots_ref.data(),
                     out_slots_pk.data(),
                     static_cast<std::size_t>(nr) * sizeof(i32)
                 ) != 0)) {
                std::fprintf(stderr, "FAIL[TEST 43]: step=%d TV gids/slots mismatch\n", step);
                return false;
            }
            free_head += nr;
            total_tv_captured += nr;
        }
        p_ref.step_and_encode(0, step_acts.data(), true, true, true);
        p_pk.step_and_encode(0, step_acts.data(), true, true, true);
    }

    if (total_tv_captured <= 0 || store_ref.tok_pub != store_pk.tok_pub ||
        store_ref.priv_extra != store_pk.priv_extra || store_ref.events != store_pk.events ||
        store_ref.event_lens != store_pk.event_lens || store_ref.ch_desc != store_pk.ch_desc ||
        store_ref.seat != store_pk.seat || store_ref.weight != store_pk.weight ||
        store_ref.u4 != store_pk.u4) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: TvHostRingBridge pending pool bit mismatch (captured=%d)\n",
            total_tv_captured
        );
        return false;
    }

    // Verify 4-tick staged raw_k_buffer(0) bit-exact parity.
    if (!verify_raw_flat_parity(
            p_ref.raw_k_buffer(0).flat_u32.ptr,
            p_ref.raw_k_buffer(0).layout,
            p_pk.raw_k_buffer(0).flat_u32.ptr,
            p_pk.raw_k_buffer(0).layout,
            4 * kB,
            false,
            "pool_raw_k4"
        )) {
        return false;
    }

    // Verify 2-bucket league step_encode_and_pack_flat_split works identically on packed pool.
    {
        std::vector<u8> seat_min(kB, 0U);
        for (int g = 0; g < kB; ++g) {
            seat_min[static_cast<std::size_t>(g)] = ((g & 3) == 0) ? 1U : 0U;
        }
        const auto& bfr = p_ref.buffers(0);
        for (int g = 0; g < kB; ++g) {
            const int lc = bfr.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bfr.cand_action_id_bk.ptr[g * 32] : 0;
        }
        const StepEncodeOpts opts{true, true, true, false, false, true, false};
        const StepPackFlatSplitResult sr = p_ref.step_encode_and_pack_flat_split(
            0,
            step_acts.data(),
            seat_min.data(),
            false,
            56,
            24,
            opts
        );
        const StepPackFlatSplitResult sp = p_pk.step_encode_and_pack_flat_split(
            0,
            step_acts.data(),
            seat_min.data(),
            false,
            56,
            24,
            opts
        );
        if (sr.actual_tc != sp.actual_tc || sr.view.fb->last_n_maj != sp.view.fb->last_n_maj ||
            sr.view.fb->last_n_min != sp.view.fb->last_n_min ||
            !sp.view.fb->layout.packed_tok_pub ||
            sp.view.bf16_u16_len != sp.view.fb->layout.split_tail_u32() * 2U) {
            std::fprintf(stderr, "FAIL[TEST 43]: 2-bucket league packed split metadata mismatch\n");
            return false;
        }
        const auto& Lr = sr.view.fb->layout;
        const auto& Lp = sp.view.fb->layout;
        const u32* br = sr.view.fb->flat_u32.ptr;
        const u32* bp = sp.view.fb->flat_u32.ptr;
        u16 unp[kTpuTokenFloatsV72];
        for (int j = 0; j < 56; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            unpack_actor_tokens_v72_packed_ref(
                bp + Lp.maj_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
                reinterpret_cast<const u16*>(bp + Lp.maj_tok_meta_u16.start) +
                    ju * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    reinterpret_cast<const u16*>(br + Lr.maj_tok_u16.start) + ju * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: league maj packed mismatch j=%d\n", j);
                return false;
            }
        }
        for (int j = 0; j < 24; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            unpack_actor_tokens_v72_packed_ref(
                bp + Lp.min_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
                reinterpret_cast<const u16*>(bp + Lp.min_tok_meta_u16.start) +
                    ju * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    reinterpret_cast<const u16*>(br + Lr.min_tok_u16.start) + ju * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: league min packed mismatch j=%d\n", j);
                return false;
            }
        }
    }

    // Wire v8 spot check on MahCuTpuPool (4 steps, verifying tok_ext in BF16 prefix).
    {
        MahCuTpuPool p8_ref(
            tables_dir,
            16,
            1,
            2,
            0x145D9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kTpuWireVersionV8,
            false
        );
        MahCuTpuPool p8_pk(
            tables_dir,
            16,
            1,
            2,
            0x145D9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kTpuWireVersionV8,
            true
        );
        p8_ref.reset_cohort(0, true, true);
        p8_pk.reset_cohort(0, true, true);
        if (p8_pk.buffers(0).raw1_layout.tok_ext_u16.end >
            p8_pk.buffers(0).raw1_layout.split_tail_u32()) {
            std::fprintf(stderr, "FAIL[TEST 43]: v8 tok_ext_u16 crossed split_tail_u32\n");
            return false;
        }
        std::vector<i32> a8(16, 0);
        for (int stp = 0; stp < 4; ++stp) {
            if (!verify_raw_flat_parity(
                    p8_ref.buffers(0).raw1_u32.ptr,
                    p8_ref.buffers(0).raw1_layout,
                    p8_pk.buffers(0).raw1_u32.ptr,
                    p8_pk.buffers(0).raw1_layout,
                    16,
                    true,
                    "pool_v8"
                )) {
                return false;
            }
            const auto& bf = p8_ref.buffers(0);
            for (int g = 0; g < 16; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                a8[static_cast<std::size_t>(g)] = (lc > 0)
                    ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))]
                    : 0;
            }
            p8_ref.step_and_encode(0, a8.data(), true, true, true);
            p8_pk.step_and_encode(0, a8.data(), true, true, true);
        }
    }

    out_r1_ref_total = r1_ref.total_words;
    out_r1_pk_total = r1_pk.total_words;
    out_total_tv_captured = total_tv_captured;
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
