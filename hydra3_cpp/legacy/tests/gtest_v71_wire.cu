#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "../cuda/detail/token_pack_v71.cuh"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif
#ifndef HYDRA3_TEST_ASSETS_DIR
#define HYDRA3_TEST_ASSETS_DIR "mahcu/assets"
#endif

namespace {

using namespace mahcu;
using namespace hydra3::kernels::detail;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
    }
}

bool eqb(const void* a, const void* b, std::size_t n) {
    return std::memcmp(a, b, n) == 0;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    std::size_t n = 0U;

    explicit DevBuf(std::size_t cnt) : n(cnt) {
        if (n > 0U) {
            ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
        }
    }

    DevBuf(const T* h, std::size_t cnt) : DevBuf(cnt) {
        if (n > 0U) {
            ck(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
        }
    }

    ~DevBuf() {
        cudaFree(p);
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void zero() const {
        ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    }

    std::vector<T> dl() const {
        std::vector<T> o(n);
        if (n > 0U) {
            ck(cudaMemcpy(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        }
        return o;
    }
};

const Tables& host_tables() {
    static TableSet ts{};
    static bool ok = false;
    if (!ok) {
        std::string err;
        if (!load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) {
            throw std::runtime_error("load_tables: " + err);
        }
        ok = true;
    }
    return ts.view;
}

std::uint32_t crc32_u16_le(const u16* data, std::size_t n) {
    std::uint32_t c = 0xFFFFFFFFU;
    const auto* b = reinterpret_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0U; i < n * 2U; ++i) {
        c ^= b[i];
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1U) ^ ((c & 1U) != 0U ? 0xEDB88320U : 0U);
        }
    }
    return ~c;
}

struct DevTablesLight {
    DevBuf<u32> h, sh;
    DevBuf<u8> fl;
    Tables t{};

    explicit DevTablesLight(const Tables& src)
        : h(src.hand_bits, 61036U),
          sh(src.shanten, kShantenRowCount),
          fl(src.suit_flags, kSuitFlagsBytes) {
        t.hand_bits = h.p;
        t.shanten = sh.p;
        t.suit_flags = fl.p;
    }
};

struct StateV71Out {
    std::vector<u16> tok;
    std::vector<i8> desc;
    std::vector<float> priv;
    std::vector<u8> b1, b2a;
    std::vector<u64> b2b;
};

int check_row(
    const Tables& ht,
    const State& st,
    const RuleConfig& rules,
    bool pub,
    const StateV71Out& g,
    std::size_t i,
    i8* comp_out = nullptr
) {
    std::vector<u16> ct(kTokenFloatsV71);
    std::vector<i8> cd(kActionDescriptorIntsV71);
    std::vector<float> cp(kPrivFeatDimV71);
    ShantenOutV71 sh{};
    encode_actor_tokens_v71(ht, st, rules, pub, ct.data(), &sh);
    const int cnt = encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, cd.data(), comp_out);
    BeliefTargetsV71 bel{};
    extract_priv_and_belief_v71(st, cp.data(), &bel, &ht);
    const u16* gt = &g.tok[i * kTokenFloatsV71];
    for (int e = 0; e < kTokenFloatsV71; ++e) {
        EXPECT_EQ(gt[e], ct[e]) << "i=" << i << " r=" << (e / 64) << " c=" << (e % 64);
    }
    EXPECT_TRUE(eqb(&g.desc[i * kActionDescriptorIntsV71], cd.data(), kActionDescriptorIntsV71));
    const float* gp = &g.priv[i * kPrivFeatDimV71];
    for (int e = 0; e < kPrivFeatDimV71; ++e) {
        EXPECT_FLOAT_EQ(gp[e], cp[e]) << "i=" << i << " priv=" << e;
    }
    EXPECT_TRUE(eqb(&g.b1[i * kTileTypes], bel.b1_owner, kTileTypes));
    EXPECT_TRUE(eqb(&g.b2a[i * 3U], bel.b2a_tenpai, 3U));
    EXPECT_TRUE(eqb(&g.b2b[i * 3U], bel.b2b_waits, 3U * sizeof(u64)));
    return cnt;
}

StateV71Out verify_states(
    const Tables& ht,
    const DevTablesLight& dt,
    const std::vector<State>& st,
    const RuleConfig& rules
) {
    const std::size_t n = st.size();
    const std::vector<u8> pm(n, 0U);
    DevBuf<State> d_st(st.data(), n);
    DevBuf<ShantenOutV71> d_sh(n);
    DevBuf<u16> d_tok(n * kTokenFloatsV71);
    DevBuf<i8> d_desc(n * kActionDescriptorIntsV71);
    DevBuf<u8> d_pm(pm.data(), n);
    DevBuf<float> d_priv(n * kPrivFeatDimV71);
    DevBuf<u8> d_b1(n * kTileTypes);
    DevBuf<u8> d_b2a(n * 3U);
    DevBuf<u64> d_b2b(n * 3U);
    const int ni = static_cast<int>(n);
    PacketV71DenseViews dv{d_tok.p, d_desc.p, d_pm.p};
    PrivBeliefV71Views pv{d_priv.p, d_b1.p, d_b2a.p, d_b2b.p};
    cuda_detail::launch_packet_v71_shanten_state(d_st.p, ni, dt.t, d_sh.p, d_pm.p, nullptr);
    cuda_detail::launch_packet_v71_core_dense_state(d_st.p, ni, d_sh.p, dv, rules, nullptr);
    cuda_detail::launch_extract_v71_priv_and_belief_state(d_st.p, ni, dt.t, pv, nullptr);
    ck(cudaDeviceSynchronize(), "sync state v71");
    StateV71Out o{d_tok.dl(), d_desc.dl(), d_priv.dl(), d_b1.dl(), d_b2a.dl(), d_b2b.dl()};
    for (std::size_t i = 0U; i < n; ++i) {
        check_row(ht, st[i], rules, false, o, i);
    }
    return o;
}

std::array<u8, kPhysicalTiles> make_wall_ids(
    const int hands[4][13],
    const std::vector<int>& draws,
    int dora_ind,
    int ura_ind
) {
    std::array<bool, kPhysicalTiles> used{};
    auto take = [&](int t37) -> u8 {
        if (t37 >= kTileTypes) {
            const std::size_t id = (t37 == 34) ? 16U : ((t37 == 35) ? 52U : 88U);
            used[id] = true;
            return static_cast<u8>(id);
        }
        for (int c = 0; c < 4; ++c) {
            const std::size_t id = static_cast<std::size_t>(t37 * 4 + c);
            if (id != 16U && id != 52U && id != 88U && !used[id]) {
                used[id] = true;
                return static_cast<u8>(id);
            }
        }
        throw std::runtime_error("exhausted face");
    };
    std::array<u8, kPhysicalTiles> ids{};
    std::array<bool, kPhysicalTiles> fill{};
    auto put = [&](int pos, int t37) {
        const auto p = static_cast<std::size_t>(pos);
        ids[p] = take(t37);
        fill[p] = true;
    };
    for (int p = 0; p < 4; ++p) {
        for (int k = 0; k < 13; ++k) {
            put(84 + p * 13 + k, hands[p][k]);
        }
    }
    for (std::size_t i = 0U; i < draws.size(); ++i) {
        put(kFirstDrawIndex - static_cast<int>(i), draws[i]);
    }
    put(kFirstDoraIndicatorIndex, dora_ind);
    put(kFirstDoraIndicatorIndex - 1, ura_ind);
    std::size_t nxt = 0U;
    for (std::size_t pos = 0U; pos < static_cast<std::size_t>(kPhysicalTiles); ++pos) {
        if (!fill[pos]) {
            while (used[nxt]) {
                ++nxt;
            }
            ids[pos] = static_cast<u8>(nxt);
            used[nxt++] = true;
        }
    }
    return ids;
}

void set_hand(State& s, int p, std::initializer_list<int> faces) {
    std::memset(s.players.hand[p], 0, kTileTypes);
    std::memset(s.players.hand_with_red[p], 0, kTileTypesWithRed);
    for (int f : faces) {
        ++s.players.hand[p][to_tile_type(f)];
        ++s.players.hand_with_red[p][f];
    }
}

TEST(V71WireTest, RecencyLutsAndPackerRoundtrip) {
    EXPECT_EQ(crc32_u16_le(kRecencyStepLut, 256U), 0x1C8E9FF5U);
    EXPECT_EQ(crc32_u16_le(kRecencyTurnLut, 32U), 0x7E7CD969U);
    EXPECT_TRUE(can_use_legacy_816b_packer(48));
    EXPECT_FALSE(can_use_legacy_816b_packer(64));
    EXPECT_THROW(reject_legacy_816b_packer_for_width(64), std::invalid_argument);
    EXPECT_NO_THROW(reject_legacy_816b_packer_for_width(48));
    EXPECT_THROW(require_v71_token_width(48), std::invalid_argument);
    EXPECT_NO_THROW(require_v71_token_width(64));

    constexpr std::size_t kG = 32U;
    CudaBatch batch(host_tables(), EngineConfig{}, static_cast<int>(kG), 0x71A1ULL);
    batch.reset();
    batch.self_play(40);
    DevBuf<u16> d_tok(kG * kTokenFloatsV71);
    DevBuf<u8> d_pk(kG * kPackedTokenBytesV71);
    DevBuf<u16> d_up(kG * kTokenFloatsV71);
    batch.encode_packet_v71_dense_async(PacketV71DenseViews{d_tok.p, nullptr, nullptr});
    batch.synchronize();
    launch_pack_tokens_v71(d_tok.p, d_pk.p, static_cast<int>(kG));
    launch_unpack_tokens_v71(d_pk.p, d_up.p, static_cast<int>(kG));
    ck(cudaDeviceSynchronize(), "pack sync");
    const auto ho = d_tok.dl();
    const auto hgp = d_pk.dl();
    const auto hgu = d_up.dl();
    std::vector<u8> hhp(kPackedTokenBytesV71);
    std::vector<u16> hhu(kTokenFloatsV71);
    for (std::size_t g = 0U; g < kG; ++g) {
        const std::size_t off = g * kTokenFloatsV71;
        pack_token_block_v71_bf16_host(&ho[off], hhp.data());
        unpack_token_block_v71_bf16_host(hhp.data(), hhu.data());
        ASSERT_TRUE(eqb(&hgp[g * kPackedTokenBytesV71], hhp.data(), kPackedTokenBytesV71));
        ASSERT_TRUE(eqb(&hgu[off], &ho[off], kTokenFloatsV71 * 2U));
        ASSERT_TRUE(eqb(hhu.data(), &ho[off], kTokenFloatsV71 * 2U));
    }
}

TEST(V71WireTest, GpuVsCpuBitExactRandomGamesAndCompactCsr) {
    const Tables& ht = host_tables();
    constexpr std::size_t ng = 32U;
    EngineConfig cfg{};
    CudaBatch batch(ht, cfg, static_cast<int>(ng), 0x55AA71ULL);
    batch.reset();
    std::vector<u8> h_pm(ng);
    for (std::size_t g = 0U; g < ng; ++g) {
        h_pm[g] = static_cast<u8>(g & 1U);
    }
    DevBuf<u16> d_tok(ng * kTokenFloatsV71), a_tok(ng * kTokenFloatsV71);
    DevBuf<i8> d_desc(ng * kActionDescriptorIntsV71), a_desc(ng * kNumActionsV71 * 16U);
    DevBuf<u8> d_pm(h_pm.data(), ng), d_b1(ng * kTileTypes), d_b2a(ng * 3U), a_lc(ng);
    DevBuf<float> d_priv(ng * kPrivFeatDimV71);
    DevBuf<u64> d_b2b(ng * 3U);
    DevBuf<u32> a_off(ng), a_dc(1U), a_ac(1U), a_ta(1U);
    DevBuf<i32> a_map(ng);
    CompactArchiveViews arch{};
    arch.tokens = a_tok.p;
    arch.desc_i8 = a_desc.p;
    arch.offsets = a_off.p;
    arch.legal_count = a_lc.p;
    arch.turn_dec_map = a_map.p;
    arch.d_dec_cursor = a_dc.p;
    arch.d_act_cursor = a_ac.p;
    arch.d_turn_active = a_ta.p;
    arch.cap_dec = static_cast<u32>(ng);
    arch.cap_act = static_cast<u32>(ng * kNumActionsV71);
    std::vector<State> st(ng);
    std::vector<i8> c_comp(kActionDescriptorIntsV71);
    for (int ckpt = 0; ckpt < 3; ++ckpt) {
        if (ckpt > 0) {
            batch.self_play(25);
        }
        a_dc.zero();
        a_ac.zero();
        batch.encode_packet_v71_dense_async(PacketV71DenseViews{d_tok.p, d_desc.p, d_pm.p});
        batch.encode_packet_v71_async(arch, nullptr, d_pm.p);
        PrivBeliefV71Views pv{d_priv.p, d_b1.p, d_b2a.p, d_b2b.p};
        batch.extract_v71_priv_and_belief_async(pv);
        batch.synchronize();
        batch.download_states(st.data());
        StateV71Out go{d_tok.dl(), d_desc.dl(), d_priv.dl(), d_b1.dl(), d_b2a.dl(), d_b2b.dl()};
        const auto hm = a_map.dl();
        const auto ho_v = a_off.dl();
        const auto hl = a_lc.dl();
        const auto hct = a_tok.dl();
        const auto hcd = a_desc.dl();
        for (std::size_t g = 0U; g < ng; ++g) {
            const int cnt = check_row(ht, st[g], cfg.rules, h_pm[g] != 0U, go, g, c_comp.data());
            if (hm[g] >= 0) {
                const auto d = static_cast<std::size_t>(hm[g]);
                const std::size_t ab = static_cast<std::size_t>(cnt) * 16U;
                ASSERT_EQ(static_cast<int>(hl[d]), cnt);
                ASSERT_TRUE(eqb(&hct[d * kTokenFloatsV71], &go.tok[g * kTokenFloatsV71], 4992U));
                ASSERT_TRUE(eqb(&hcd[ho_v[d] * 16U], c_comp.data(), ab));
            }
        }
        State perm = st[0];
        if (perm.round.next_deck_ix > perm.round.last_deck_ix) {
            i8* dk = perm.round.deck;
            std::reverse(dk + perm.round.last_deck_ix, dk + perm.round.next_deck_ix + 1);
        }
        std::vector<float> p0(kPrivFeatDimV71), p1(kPrivFeatDimV71);
        extract_priv_features_v71(st[0], p0.data(), &ht);
        extract_priv_features_v71(perm, p1.data(), &ht);
        ASSERT_TRUE(eqb(p0.data(), p1.data(), kPrivFeatDimV71 * sizeof(float)));
    }
}

TEST(V71WireTest, EdgeCasesParityAndGuards) {
    const Tables& ht = host_tables();
    DevTablesLight dt(ht);
    RuleConfig rules{};
    const int fw_h[4][13] = {
        {0, 1, 2, 12, 13, 14, 24, 25, 26, 3, 3, 3, 27},
        {4, 5, 6, 15, 16, 17, 18, 19, 20, 28, 29, 30, 27},
        {7, 8, 9, 10, 11, 21, 22, 23, 28, 29, 30, 31, 27},
        {0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 21, 32, 27}
    };
    const auto fw_wall = make_wall_ids(fw_h, {33, 31, 32, 33}, 5, 6);
    PreparedRound fw_prep{};
    prepare_round_assets(ht, rules, fw_wall.data(), fw_prep);
    State cpu_fw{}, gpu_fw_st{};
    reset_with_dealer(ht, cpu_fw, 0, fw_prep, EngineConfig{});
    CudaBatch gpu_fw(ht, EngineConfig{}, 1, 99ULL);
    int dlr0 = 0;
    gpu_fw.reset_with_ids(fw_wall.data(), &dlr0);
    for (int t = 0; t < 4; ++t) {
        const i32 act = 27;
        step(ht, cpu_fw, act, fw_prep, EngineConfig{});
        gpu_fw.step(&act);
    }
    gpu_fw.download_states(&gpu_fw_st);
    EXPECT_EQ(cpu_fw.legal_action_mask[kActionKyuushu], 1U);
    EXPECT_EQ(gpu_fw_st.legal_action_mask[kActionKyuushu], 1U);

    auto mk = [&]() {
        State s{};
        reset_with_dealer(ht, s, 0, fw_prep, EngineConfig{});
        return s;
    };
    std::vector<State> es;
    {  // Open-meld chiitoi/kokushi guard
        State s = mk();
        set_hand(s, 0, {0, 0, 2, 2, 5, 5, 9, 9, 14, 14, 27});
        s.players.meld_counts[0] = 1;
        s.players.melds[0][0] = meld_make(kActionPon, 31, 1);
        s.players.is_hand_concealed[0] = 0;
        es.push_back(s);
    }
    {  // Karaten 4-of-a-kind guard
        State s = mk();
        set_hand(s, 0, {0, 0, 0, 0, 10});
        s.players.meld_counts[0] = 3;
        s.players.melds[0][0] = meld_make(kActionPon, 27, 1);
        s.players.melds[0][1] = meld_make(kActionPon, 28, 2);
        s.players.melds[0][2] = meld_make(kActionPon, 29, 3);
        es.push_back(s);
    }
    {  // Kakan red-5 river match + gray genbutsu + 4-kan + double riichi + pass-furiten + Chankan
        State s = mk();
        s.players.melds[1][0] = meld_make(4 + kTileTypesWithRed, 4, 3);
        s.players.meld_counts[1] = 1;
        s.players.n_kan[1] = s.players.n_kan[2] = 2;
        s.players.river[0][0] =
            river_mark_claimed(river_pack_discard(34, true, false), kActionPon, 3);
        s.players.discard_counts[0] = 1;
        s.round.action_history[0][0] = 0;
        s.round.action_history[1][0] = 34;
        s.round.action_history[0][1] = s.round.action_history[0][2] = 1;
        s.round.action_history[1][1] = kActionPon;
        s.round.action_history[1][2] = static_cast<i8>(4 + kTileTypesWithRed);
        s.round.round_step = 3;
        s.players.double_riichi[2] = s.players.riichi[2] = s.players.furiten_by_pass[0] = 1;
        es.push_back(s);
        State s2 = s;
        std::memset(s2.legal_action_mask, 0, kMaxActions);
        std::memset(s2.players.legal_action_mask[0], 0, kMaxActions);
        s2.legal_action_mask[kActionRon] = s2.players.legal_action_mask[0][kActionRon] = 1;
        s2.legal_action_mask[kActionPass] = s2.players.legal_action_mask[0][kActionPass] = 1;
        s2.round.kan_declared = 1;
        s2.round.target = 4;
        s2.round.last_player = 1;
        s2.players.riichi[0] = 1;
        es.push_back(s2);
    }
    const auto res = verify_states(ht, dt, es, rules);
    const std::array<std::array<u32, 4>, 13> checks = {
        {{0, 27, 20, 0},
         {0, 27, 21, 0},
         {1, 10, 23, 0},
         {2, 4, 54, 0x3F80},
         {2, 4, 55, 0x3F80},
         {2, 4, 14, 0x3F80},
         {2, 36, 28, 0x3F80},
         {2, 34, 54, 0x3F80},
         {2, 34, 55, 0},
         {2, 38, 21, 0x3F80},
         {3, 38, 24, 0x3F80},
         {3, 34, 54, 0},
         {3, 34, 55, 0x3F80}}
    };
    for (const auto& c : checks) {
        EXPECT_EQ(res.tok[c[0] * kTokenFloatsV71 + c[1] * 64U + c[2]], static_cast<u16>(c[3]));
    }
    EXPECT_EQ(res.desc[3U * kActionDescriptorIntsV71 + kActionRon * 16U + 5U], 0);
}

TEST(V71WireTest, FusedRiichiAndCrnRoundWallKey) {
    const Tables& ht = host_tables();
    const int rh[4][13] = {
        {0, 1, 2, 9, 10, 11, 18, 19, 20, 28, 28, 28, 29},
        {3, 5, 7, 12, 14, 16, 21, 23, 25, 27, 30, 31, 33},
        {0, 2, 6, 9, 11, 15, 18, 20, 24, 27, 30, 31, 32},
        {1, 3, 8, 10, 12, 17, 19, 21, 26, 28, 30, 32, 33}
    };
    const auto wall = make_wall_ids(rh, {29, 33}, 3, 27);
    for (int fa : {kActionRiichiDiscardFirst + 29, kActionRiichiTsumogiri}) {
        EngineConfig cf{};
        cf.fused_riichi = true;
        CudaBatch bf(ht, cf, 1, 123ULL), bl(ht, EngineConfig{}, 1, 123ULL);
        int dlr = 0;
        bf.reset_with_ids(wall.data(), &dlr);
        bl.reset_with_ids(wall.data(), &dlr);
        State st0{}, sf{}, sl{};
        bf.download_states(&st0);
        ShantenOutV71 sh{};
        std::vector<u16> tok(kTokenFloatsV71);
        std::vector<i8> desc(kActionDescriptorIntsV71);
        encode_actor_tokens_v71(ht, st0, cf.rules, false, tok.data(), &sh);
        encode_action_descriptors_v71(st0, sh.riichi_tenpai_mask, desc.data());
        EXPECT_EQ(desc[kActionRiichi * 16], -1);
        i8 exp[16] = {};
        exp[0] = static_cast<i8>(fa);
        exp[1] = 3;
        exp[2] = 4;
        exp[3] = exp[7] = 29;
        exp[5] = static_cast<i8>(fa == 124);
        exp[6] = 1;
        exp[8] = exp[9] = exp[10] = -1;
        EXPECT_TRUE(eqb(&desc[static_cast<std::size_t>(fa) * 16U], exp, 16U));
        const i32 af = fa, a72 = kActionRiichi, ad = fused_riichi_discard_action(fa);
        bf.step(&af);
        bl.step(&a72);
        bl.step(&ad);
        bf.download_states(&sf);
        bl.download_states(&sl);
        EXPECT_EQ(sf.current_player, sl.current_player);
        EXPECT_EQ(sf.round.round_step, sl.round.round_step);
        EXPECT_TRUE(eqb(sf.players.river, sl.players.river, sizeof(sf.players.river)));
        EXPECT_TRUE(eqb(sf.legal_action_mask, sl.legal_action_mask, kMaxActions));
        EXPECT_TRUE(eqb(sf.round.score, sl.round.score, sizeof(sf.round.score)));
    }
    EngineConfig crn{};
    crn.crn_round_wall_key = true;
    State sa{}, sb{};
    u32 da = 0U, db = 5U;
    reset_with_seed(ht, sa, 0xCAFEBABEULL, da, crn);
    reset_with_seed(ht, sb, 0xCAFEBABEULL, db, crn);
    EXPECT_TRUE(eqb(sa.round.deck, sb.round.deck, kPhysicalTiles));
    sa.round.terminated_round = sa.players.has_won[1] = 1;
    sb.round.honba = 2;
    sb.round.terminated_round = sb.players.has_won[2] = 1;
    EXPECT_EQ(next_round_wall_key(sa, da, true), crn_wall_key(1, 0));
    EXPECT_EQ(next_round_wall_key(sb, db, true), crn_wall_key(1, 0));
    EXPECT_NE(next_round_wall_key(sa, da, false), next_round_wall_key(sb, db, false));
}

#ifdef HYDRA3_HAS_BC_RUST
TEST(V71WireTest, GpuCpuRustBitExactCrossCheck) {
    const Tables& ht = host_tables();
    DevTablesLight dt(ht);
    const int hands[4][13] = {
        {0, 1, 2, 9, 10, 11, 18, 19, 20, 34, 4, 27, 28},
        {27, 27, 3, 5, 7, 12, 14, 16, 21, 23, 25, 30, 33},
        {0, 2, 6, 9, 11, 15, 18, 20, 24, 28, 30, 31, 32},
        {1, 3, 8, 10, 12, 17, 19, 21, 26, 29, 30, 31, 32}
    };
    const auto wall = make_wall_ids(hands, {29, 33, 33, 28, 31, 32}, 3, 27);
    EngineConfig cfg{};
    cfg.fused_riichi = true;
    PreparedRound prep{};
    prepare_round_assets(ht, cfg.rules, wall.data(), prep);
    State st{};
    reset_with_dealer(ht, st, 0, prep, cfg);
    const std::string mjai = R"json({"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","5mr","5m","E","S"],["E","E","4m","6m","8m","4p","6p","8p","4s","6s","8s","N","C"],["1m","3m","7m","1p","3p","7p","1s","3s","7s","S","N","P","F"],["2m","4m","9m","2p","4p","9p","2s","4s","9s","W","N","P","F"]]}
{"type":"tsumo","actor":0,"pai":"W"}
{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}
{"type":"pon","actor":1,"target":0,"pai":"E","consumed":["E","E"]}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"S"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"W","tsumogiri":false}
{"type":"reach_accepted","actor":0}
{"type":"tsumo","actor":1,"pai":"P"}
{"type":"dahai","actor":1,"pai":"P","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"F"}
{"type":"dahai","actor":2,"pai":"S","tsumogiri":false}
{"type":"hora","actor":0,"target":2,"pai":"S","scores":[36000,25000,14000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";
    const int acts[9] = {27, 75, 33, 71, 71, 116, 71, 28, 74};
    std::vector<State> snaps;
    u32 deal = 0U;
    for (int act : acts) {
        snaps.push_back(st);
        WallSlot slot{};
        step_core_external<false, true>(ht, st, act, slot, 0ULL, deal, cfg);
    }
    H3BcReplayV71Result r{};
    const auto* raw = reinterpret_cast<const std::uint8_t*>(mjai.data());
    ASSERT_EQ(h3_bc_replay_v71_bytes(raw, mjai.size(), HYDRA3_TEST_ASSETS_DIR, &r), 0)
        << h3_bc_last_error();
    ASSERT_EQ(r.decisions, snaps.size());
    const auto g = verify_states(ht, dt, snaps, cfg.rules);
    std::vector<u16> tmp(kTokenFloatsV71);
    std::vector<i8> comp(kActionDescriptorIntsV71);
    for (std::size_t d = 0U; d < snaps.size(); ++d) {
        ASSERT_TRUE(eqb(r.tokens_bf16 + d * kTokenFloatsV71, &g.tok[d * kTokenFloatsV71], 4992U));
        ShantenOutV71 sh{};
        encode_actor_tokens_v71(ht, snaps[d], cfg.rules, false, tmp.data(), &sh);
        const int lc =
            encode_action_descriptors_v71(snaps[d], sh.riichi_tenpai_mask, nullptr, comp.data());
        ASSERT_EQ(static_cast<int>(r.legal_u8[d]), lc);
        const i8* ra = r.actions_i8 + static_cast<std::size_t>(r.offsets_u32[d]) * 16U;
        ASSERT_TRUE(eqb(ra, comp.data(), static_cast<std::size_t>(lc) * 16U));
        EXPECT_EQ(ra[static_cast<std::size_t>(r.chosen_u8[d]) * 16U], static_cast<i8>(acts[d]));
        ASSERT_TRUE(eqb(r.b1_owner_u8 + d * kTileTypes, &g.b1[d * kTileTypes], kTileTypes));
        ASSERT_TRUE(eqb(r.b2a_tenpai_u8 + d * 3U, &g.b2a[d * 3U], 3U));
        ASSERT_TRUE(eqb(r.b2b_waits_u64 + d * 3U, &g.b2b[d * 3U], 3U * sizeof(u64)));
    }
    h3_bc_replay_v71_free(&r);
}
#endif

}  // namespace
