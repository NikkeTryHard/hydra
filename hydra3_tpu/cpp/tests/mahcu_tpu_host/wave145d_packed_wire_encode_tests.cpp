#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave145d_packed_wire_part1(
    const std::string& tables_dir,
    std::size_t& out_ref_tw_init,
    std::size_t& out_pk_tw_init,
    double& out_sp_ratio,
    int& out_sp_bucket_drops
) {
    // 1. Cleanly reject unsupported wire_version == 7 when packed_tok_pub == true.
    if (!expect_throws<std::invalid_argument>(
            [&]() {
                BeliefSearchPool
                    bad_sp(tables_dir, 64, 2, RuleConfig::tenhou_houou(), kWireVersionV73, 2, true);
            },
            "TEST 43 BeliefSearchPool v7 packed_tok_pub=true"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                MahCuTpuPool bad_p(
                    tables_dir,
                    64,
                    1,
                    2,
                    1ULL,
                    0,
                    16,
                    false,
                    1,
                    true,
                    false,
                    kWireVersionV73,
                    true
                );
            },
            "TEST 43 MahCuTpuPool v7 packed_tok_pub=true"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_part_layout(64, 0, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_part_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_part4_layout(32, 16, 8, 8, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_part4_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_raw_k_layout(1, 64, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_raw_k_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_boot_layout(64, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_boot_layout v7 packed"
        )) {
        return false;
    }

    auto verify_flat_pub_parity = [](const FlatPartBuffer& fb_ref,
                                     const FlatPartBuffer& fb_pk,
                                     int bucket,
                                     bool check_ext,
                                     const char* tag) -> bool {
        const auto& Lr = fb_ref.layout;
        const auto& Lp = fb_pk.layout;
        if (Lr.packed_tok_pub || !Lp.packed_tok_pub || Lr.b_maj != bucket || Lp.b_maj != bucket ||
            Lr.b_min != 0 || Lp.b_min != 0 || Lp.wire_version != Lr.wire_version) {
            std::fprintf(stderr, "FAIL[TEST 43 %s]: layout header mismatch\n", tag);
            return false;
        }
        const std::size_t s_tail = Lp.split_tail_u32();
        if (Lp.maj_tok_meta_u16.start != 0U || Lp.maj_tok_meta_u16.end > s_tail ||
            Lp.maj_tok_tile_u32.start != s_tail || (check_ext && Lp.maj_tok_ext_u16.end > s_tail)) {
            std::fprintf(
                stderr,
                "FAIL[TEST 43 %s]: split-BF16 prefix/tail invariant failed\n",
                tag
            );
            return false;
        }
        const u32* br = fb_ref.flat_u32.ptr;
        const u32* bp = fb_pk.flat_u32.ptr;
        const auto* ref_tok = reinterpret_cast<const u16*>(br + Lr.maj_tok_u16.start);
        const auto* pk_meta = reinterpret_cast<const u16*>(bp + Lp.maj_tok_meta_u16.start);
        const u32* pk_tile = bp + Lp.maj_tok_tile_u32.start;
        const std::size_t evu = static_cast<std::size_t>(Lr.max_events);
        const auto bu = static_cast<std::size_t>(bucket);

        u16 unpacked[kTpuTokenFloatsV72];
        for (int i = 0; i < bucket; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                pk_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                pk_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                unpacked,
                false
            );
            if (std::memcmp(
                    unpacked,
                    ref_tok + iu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_pub bit mismatch at lane=%d\n", tag, i);
                return false;
            }
            if (check_ext &&
                std::memcmp(
                    bp + Lp.maj_tok_ext_u16.start +
                        iu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    br + Lr.maj_tok_ext_u16.start +
                        iu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_ext bit mismatch at lane=%d\n", tag, i);
                return false;
            }
            if (std::memcmp(
                    bp + Lp.maj_ev_u32.start + iu * evu,
                    br + Lr.maj_ev_u32.start + iu * evu,
                    evu * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    bp + Lp.maj_desc_bk_i8.start + iu * 32U * 4U,
                    br + Lr.maj_desc_bk_i8.start + iu * 32U * 4U,
                    32U * 16U
                ) != 0 ||
                bp[Lp.meta_i32.start + iu] != br[Lr.meta_i32.start + iu] ||
                bp[Lp.meta_i32.start + bu + iu] != br[Lr.meta_i32.start + bu + iu]) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 43 %s]: ev/desc/meta bit mismatch at lane=%d\n",
                    tag,
                    i
                );
                return false;
            }
        }
        return true;
    };

    // 2. BeliefSearchPool packed_tok_pub=true vs false (wire_version=6, 40 plies + dirty_maj + boot).
    constexpr int kCap = 128;

    constexpr int kG = 4;

    constexpr int kM = 3;

    constexpr int kK = 8;

    constexpr int kTotal = kG * kM * kK;
    // 96 active + 32 zero-padded in 128-lane bucket
    std::vector<float> flat_w(kH3Grp2PayloadFloats, 0.0F);

    for (std::size_t i = 0U; i < flat_w.size(); ++i) {
        const u64 h = splitmix64(0x145D0001ULL + static_cast<u64>(i));
        flat_w[i] = (static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F) * 0.15F;
    }

    H3Grp2Mlp vgrp;

    vgrp.set_flat_weights(flat_w.data(), flat_w.size());

    BeliefSearchPool
        sp_ref(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 2, false);

    BeliefSearchPool
        sp_pk(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 2, true);

    if (sp_ref.packed_tok_pub() || !sp_pk.packed_tok_pub()) {
        std::fprintf(stderr, "FAIL[TEST 43]: BeliefSearchPool packed_tok_pub() getter mismatch\n");
        return false;
    }

    sp_ref.set_vgrp(vgrp);

    sp_pk.set_vgrp(vgrp);

    const std::size_t ref_tw_init = sp_ref.slot_bank(0).flat_pub.layout.total_words;

    const std::size_t pk_tw_init = sp_pk.slot_bank(0).flat_pub.layout.total_words;

    const double sp_ratio = static_cast<double>(ref_tw_init) / static_cast<double>(pk_tw_init);

    if (sp_ratio < 2.90 || sp_ratio > 3.05 ||
        sp_pk.slot_bank(0).flat_pub.flat_u32.count != pk_tw_init) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: BeliefSearchPool total_words ratio=%.3f (ref=%zu pk=%zu)\n",
            sp_ratio,
            ref_tw_init,
            pk_tw_init
        );
        return false;
    }

    // Gather 4 mid-round roots with >= 3 legal discard candidates.
    MahCuTpuPool seed_p(tables_dir, 16, 1, 2, 0x145D1000ULL, 0, 16);

    seed_p.reset_cohort(0, false, true);

    std::vector<i32> s_acts(16, 0);

    for (int stp = 0; stp < 18; ++stp) {
        const auto& bf = seed_p.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            s_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))] : 0;
        }
        seed_p.step_and_encode(0, s_acts.data(), false, true, true);
    }

    std::vector<State> roots(kG);

    std::vector<i32> cands(kG * kM, -1);

    std::vector<u8> worlds(static_cast<std::size_t>(kG * kK) * 148U, 0U);

    std::vector<u8> wvalid(static_cast<std::size_t>(kG * kK), 1U);

    int found_g = 0;

    for (int g = 0; g < 16 && found_g < kG; ++g) {
        const State& st = seed_p.state(0, g);
        if (st.terminated) {
            continue;
        }
        std::vector<i32> legal_d;
        for (int a = 0; a < 34; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                legal_d.push_back(a);
            }
        }
        if (static_cast<int>(legal_d.size()) < kM) {
            continue;
        }
        roots[static_cast<std::size_t>(found_g)] = st;
        for (int mi = 0; mi < kM; ++mi) {
            cands[static_cast<std::size_t>(found_g * kM + mi)] =
                legal_d[static_cast<std::size_t>(mi)];
        }
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_ref.tables(),
            st,
            nullptr,
            nullptr,
            kK,
            0x145D2000ULL + static_cast<u64>(found_g),
            1.35F,
            0,
            sp_ref.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(found_g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
        ++found_g;
    }

    if (found_g != kG) {
        std::fprintf(stderr, "FAIL[TEST 43]: failed to gather %d roots\n", kG);
        return false;
    }

    const std::vector<int> s2_buckets = {16, 32, 64, 96, 128};

    sp_ref.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);

    sp_pk.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);

    auto load_pair = [&](u64 wave_seed) -> bool {
        Stage2WaveInput in{};
        in.root_states = roots.data();
        in.G = kG;
        in.m = kM;
        in.K = kK;
        in.worlds_g_k_4x37 = worlds.data();
        in.cand_actions_g_m = cands.data();
        in.world_valid_g_k = wvalid.data();
        in.wave_seed = wave_seed;
        in.payoff = kDefaultPayoffPl120;
        const int nr = sp_ref.load_stage2_wave(0, in, kCap, true);
        const int np = sp_pk.load_stage2_wave(0, in, kCap, true);
        if (nr != np || nr <= 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: load_stage2_wave mismatch nr=%d np=%d\n", nr, np);
            return false;
        }
        return verify_flat_pub_parity(
            sp_ref.pack_slot_flat_pub_u32(0, kCap),
            sp_pk.pack_slot_flat_pub_u32(0, kCap),
            kCap,
            false,
            "sp_ply0"
        );
    };

    if (!load_pair(0x145D3000ULL)) {
        return false;
    }

    // Exercise pack_slot_flat_pub_indexed_u32 shrinking dirty_maj (50 -> 11) + pack_slot_flat_boot_u32.
    {
        std::vector<i32> idx50(50);
        for (int i = 0; i < 50; ++i) {
            idx50[static_cast<std::size_t>(i)] = (i * 2) % kTotal;
        }
        if (!verify_flat_pub_parity(
                sp_ref.pack_slot_flat_pub_indexed_u32(0, idx50.data(), 50, 64),
                sp_pk.pack_slot_flat_pub_indexed_u32(0, idx50.data(), 50, 64),
                64,
                false,
                "sp_idx50"
            )) {
            return false;
        }
        std::vector<i32> idx11(11);
        for (int i = 0; i < 11; ++i) {
            idx11[static_cast<std::size_t>(i)] = i * 7;
        }
        if (!verify_flat_pub_parity(
                sp_ref.pack_slot_flat_pub_indexed_u32(0, idx11.data(), 11, 64),
                sp_pk.pack_slot_flat_pub_indexed_u32(0, idx11.data(), 11, 64),
                64,
                false,
                "sp_idx11_dirty_shrink"
            )) {
            return false;
        }
        sp_ref.encode_open_leaves_priv(0);
        sp_pk.encode_open_leaves_priv(0);
        const FlatBootBuffer& br = sp_ref.pack_slot_flat_boot_u32(0, 64);
        const FlatBootBuffer& bp = sp_pk.pack_slot_flat_boot_u32(0, 64);
        if (!bp.layout.packed_tok_pub ||
            bp.layout.tok_tile_u32.start != bp.layout.split_tail_u32()) {
            std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer packed layout mismatch\n");
            return false;
        }
        const auto* r_tok =
            reinterpret_cast<const u16*>(br.flat_u32.ptr + br.layout.tok_pub_u16.start);
        const auto* p_meta =
            reinterpret_cast<const u16*>(bp.flat_u32.ptr + bp.layout.tok_meta_u16.start);
        const u32* p_tile = bp.flat_u32.ptr + bp.layout.tok_tile_u32.start;
        u16 unp[kTpuTokenFloatsV72];
        for (int i = 0; i < 64; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                p_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                p_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    r_tok + iu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer tok_pub mismatch at %d\n", i);
                return false;
            }
        }
        if (std::memcmp(
                bp.flat_u32.ptr + bp.layout.priv_extra_u16.start,
                br.flat_u32.ptr + br.layout.priv_extra_u16.start,
                64U * 39U * 16U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                bp.flat_u32.ptr + bp.layout.ev_u32.start,
                br.flat_u32.ptr + br.layout.ev_u32.start,
                64U * static_cast<std::size_t>(br.layout.max_events) * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                bp.flat_u32.ptr + bp.layout.meta_i32.start,
                br.flat_u32.ptr + br.layout.meta_i32.start,
                128U * sizeof(u32)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer priv/ev/meta mismatch\n");
            return false;
        }
    }

    std::vector<i32> sp_acts(static_cast<std::size_t>(kCap), 0);

    int sp_bucket_drops = 0;

    int sp_reloads = 0;

    for (int ply = 0; ply < 40; ++ply) {
        if (sp_ref.slot_bank(0).n_active <= 0) {
            ++sp_reloads;
            if (!load_pair(0x145D3000ULL + static_cast<u64>(sp_reloads) * 17ULL)) {
                return false;
            }
        }
        const auto& bkr = sp_ref.slot_bank(0);
        const int nc = bkr.n_compacted;
        const int prev_b = bkr.active_pub_bucket;
        const FlatPartBuffer* cur_fb =
            (bkr.cur_pub_buf != nullptr) ? bkr.cur_pub_buf : &bkr.flat_pub;
        const auto* lc_p = reinterpret_cast<const i32*>(
            cur_fb->flat_u32.ptr + cur_fb->layout.meta_i32.start +
            static_cast<std::size_t>(cur_fb->layout.b_maj)
        );
        for (int i = 0; i < nc; ++i) {
            const int lc = lc_p[static_cast<std::size_t>(i)];
            sp_acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply * 3 + i) % lc) : 0;
        }
        const StepAndPackResult rr =
            sp_ref.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
        const StepAndPackResult rp =
            sp_pk.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
        if (rr.n_active != rp.n_active || rr.bucket != rp.bucket) {
            std::fprintf(
                stderr,
                "FAIL[TEST 43]: ply=%d step result mismatch (%d,%d) vs (%d,%d)\n",
                ply,
                rr.n_active,
                rr.bucket,
                rp.n_active,
                rp.bucket
            );
            return false;
        }
        if (rr.n_active > 0) {
            if (rr.bucket < prev_b) {
                ++sp_bucket_drops;
            }
            if (!verify_flat_pub_parity(
                    *rr.flat_buf,
                    *rp.flat_buf,
                    rr.bucket,
                    false,
                    "sp_ply_loop"
                )) {
                return false;
            }
        }
        const auto& bk_a = sp_ref.slot_bank(0);
        const auto& bk_b = sp_pk.slot_bank(0);
        if (std::memcmp(bk_a.active.ptr, bk_b.active.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(bk_a.latched.ptr, bk_b.latched.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(
                bk_a.leaf_util.ptr,
                bk_b.leaf_util.ptr,
                static_cast<std::size_t>(kCap) * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bk_a.leaf_util4.ptr,
                bk_b.leaf_util4.ptr,
                static_cast<std::size_t>(kCap) * 4U * sizeof(float)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: ply=%d active/latched/leaf_util mismatch\n", ply);
            return false;
        }
    }

    // Wire v8 spot check on BeliefSearchPool (4 plies, verifying tok_ext in BF16 prefix).
    {
        BeliefSearchPool
            sp8_ref(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kTpuWireVersionV8, 1, false);
        BeliefSearchPool
            sp8_pk(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kTpuWireVersionV8, 1, true);
        sp8_ref.set_vgrp(vgrp);
        sp8_pk.set_vgrp(vgrp);
        sp8_ref.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);
        sp8_pk.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);
        Stage2WaveInput in8{};
        in8.root_states = roots.data();
        in8.G = kG;
        in8.m = kM;
        in8.K = kK;
        in8.worlds_g_k_4x37 = worlds.data();
        in8.cand_actions_g_m = cands.data();
        in8.world_valid_g_k = wvalid.data();
        in8.wave_seed = 0x145D8000ULL;
        in8.payoff = kDefaultPayoffPl120;
        (void)sp8_ref.load_stage2_wave(0, in8, kCap, true);
        (void)sp8_pk.load_stage2_wave(0, in8, kCap, true);
        if (!verify_flat_pub_parity(
                sp8_ref.pack_slot_flat_pub_u32(0, kCap),
                sp8_pk.pack_slot_flat_pub_u32(0, kCap),
                kCap,
                true,
                "sp_v8_ply0"
            )) {
            return false;
        }
        for (int ply = 0; ply < 4 && sp8_ref.slot_bank(0).n_active > 0; ++ply) {
            const int nc = sp8_ref.slot_bank(0).n_compacted;
            std::fill_n(sp_acts.data(), static_cast<std::size_t>(nc), 0);
            const StepAndPackResult rr =
                sp8_ref.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
            const StepAndPackResult rp =
                sp8_pk.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
            if (rr.n_active != rp.n_active || rr.bucket != rp.bucket) {
                std::fprintf(stderr, "FAIL[TEST 43]: v8 BeliefSearchPool step mismatch\n");
                return false;
            }
            if (rr.n_active > 0 &&
                !verify_flat_pub_parity(*rr.flat_buf, *rp.flat_buf, rr.bucket, true, "sp_v8")) {
                return false;
            }
        }
    }

    out_ref_tw_init = ref_tw_init;
    out_pk_tw_init = pk_tw_init;
    out_sp_ratio = sp_ratio;
    out_sp_bucket_drops = sp_bucket_drops;
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
