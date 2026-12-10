#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3::v71 {
namespace {

constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;
constexpr std::array<unsigned int, 13> kKindBit{8U, 1U, 1U, 2U, 4U, 4U, 4U, 0U, 0U, 0U, 0U, 0U, 0U};

void cp(void* d, const void* s, std::size_t n, cudaMemcpyKind k, cudaStream_t st) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, s, n, k, st), "eval v71 memcpy");
    }
}

[[nodiscard]] bool workspace_configs_match(
    const V71ModelConfig& a,
    const V71ModelConfig& b
) noexcept {
    return a.depth == b.depth && a.width == b.width && a.heads == b.heads && a.ff == b.ff &&
        a.token_width == b.token_width && a.pma_seeds == b.pma_seeds &&
        a.critic_classes == b.critic_classes && a.hl_gauss_bins == b.hl_gauss_bins &&
        a.is_priv_critic == b.is_priv_critic && a.enable_belief_heads == b.enable_belief_heads;
}

struct SideCombat {
    std::uint64_t ron = 0U, tsumo = 0U, houjuu = 0U, rii_opp = 0U, rii_take = 0U;
    std::uint64_t call_opp = 0U, call_take = 0U, orii_opp = 0U, orii_take = 0U;
    std::uint64_t tedashi = 0U, tsumogiri = 0U;
    std::array<std::uint64_t, 4> round_dec{};
    std::array<std::uint64_t, 4> round_call{};
};

struct EvalState {
    GpuArena arena;
    mahcu::CompactArchiveViews turn{};
    kernels::BcV71GatherViews gv{};
    kernels::BcV71GatherViews gv_cand{};
    std::uint32_t* d_idx = nullptr;
    std::uint32_t* d_cand_rows = nullptr;
    std::uint32_t* d_ref_rows = nullptr;
    std::uint32_t* d_eval_counts = nullptr;
    unsigned long long* d_combat_u64 = nullptr;
    std::uint32_t* h_eval_pin = nullptr;
    float* d_logits = nullptr;
    float* d_logits_cand = nullptr;
    int max_acts = 0;
    bool use_gpu_eval = false;
    const V71PolicyParams *cand_p = nullptr, *ref_p = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71PolicyRunner* runner_cand = nullptr;
    V71ForwardWorkspace *ws_cand = nullptr, *ws_ref = nullptr;
    V71SharedForwardWorkspace* sh_ws = nullptr;
    V71SharedForwardWorkspace* sh_ws_cand = nullptr;
    V71RolloutGraphRunner* gr_run = nullptr;
    V71RolloutGraphRunner* gr_run_cand = nullptr;
    cudaStream_t s_cand = nullptr;
    cudaEvent_t ev_cand_done = nullptr;
    std::vector<std::uint16_t> h_slot;
    std::vector<std::uint8_t> h_u8;
    std::vector<std::uint32_t> h_off, cand_rows, ref_rows;
    std::array<const V71PolicyParams*, 3> mixed_ref_p{nullptr, nullptr, nullptr};
    std::array<std::vector<std::uint32_t>, 3> mixed_rows;
    int mixed_block_base = 0;
    std::vector<std::int8_t> h_desc;
    std::vector<float> h_logits;
    std::vector<std::int32_t> h_act;
    std::unique_ptr<V71OorasuPmcpaRunner> oorasu;
    GpuArena oorasu_dev_arena;
    mahcu::MahcuOorasuMeta* d_oorasu_meta = nullptr;
    std::uint32_t* d_oorasu_any = nullptr;
    std::vector<mahcu::MahcuOorasuMeta> h_mahcu_oorasu;
    std::vector<V71OorasuDecisionMeta> h_oorasu_meta;
    std::vector<std::uint8_t> h_oorasu_kind;
    std::vector<std::uint32_t> h_oorasu_off;
    std::vector<std::uint8_t> h_oorasu_lc;
    std::vector<std::int8_t> h_oorasu_desc;
    std::vector<float> h_oorasu_logits;
    std::size_t g_stride = 0U;
    std::vector<int> rank_sums;
    std::vector<std::array<int, 4>> block_placements;
    std::array<int, 4> seat_totals{}, placements{};
    std::array<double, 2> score_sum{};
    std::array<std::uint64_t, 2> busts{};
    std::array<SideCombat, 2> side{};

    EvalState(int g_cap, int a_cap, cudaStream_t s, bool gpu_eval)
        : max_acts(a_cap), use_gpu_eval(gpu_eval), g_stride(static_cast<std::size_t>(g_cap)) {
        const auto g = g_stride;
        const auto a = static_cast<std::size_t>(a_cap);
        ArenaPlanner p;
        const std::size_t o_u16 = p.reserve<std::uint16_t>(g * 2497U, 64U);
        const std::size_t o_i8 = p.reserve<std::int8_t>(a * 32U, 64U);
        const std::size_t o_u32 = p.reserve<std::uint32_t>(g * (gpu_eval ? 5U : 3U) + 12U, 64U);
        const std::size_t o_u8 = p.reserve<std::uint8_t>(g * 5U, 64U);
        const std::size_t o_f32 = p.reserve<float>(g * 2496U + a, 64U);
        const std::size_t o_u64 = gpu_eval
            ? p.reserve<unsigned long long>(
                  2U * static_cast<std::size_t>(kernels::kEvalSideCombatSlots),
                  64U
              )
            : 0U;
        arena.allocate(p.total_bytes(256U));
        arena.zero_async(s);
        auto* u16 = arena.at<std::uint16_t>(o_u16);
        auto* i8 = arena.at<std::int8_t>(o_i8);
        auto* u32 = arena.at<std::uint32_t>(o_u32);
        auto* u8 = arena.at<std::uint8_t>(o_u8);
        auto* f32 = arena.at<float>(o_f32);
        turn.tokens = u16;
        turn.slot = u16 + g * 2496U;
        turn.desc_i8 = i8;
        turn.offsets = u32;
        turn.d_dec_cursor = u32 + g * 3U;
        turn.d_act_cursor = turn.d_dec_cursor + 1;
        turn.d_turn_active = turn.d_dec_cursor + 2;
        turn.legal_count = u8;
        turn.seat = u8 + g;
        turn.step_flags = u8 + g * 2U;
        turn.round_id = u8 + g * 4U;
        d_idx = u32 + g;
        gv.row_idx = d_idx;
        gv.src_tok = turn.tokens;
        gv.src_desc = turn.desc_i8;
        gv.src_off = turn.offsets;
        gv.src_lc = turn.legal_count;
        gv.dst_tok_f32 = f32;
        gv.dst_desc = i8 + a * 16U;
        gv.dst_off = u32 + g * 2U;
        gv.dst_lc = u8 + g * 3U;
        gv.dst_total_cands = turn.d_dec_cursor + 8;
        gv.dst_overflow_cnt = turn.d_dec_cursor + 9;
        d_logits = f32 + g * 2496U;
        if (gpu_eval) {
            // Contiguous 32B header: [0..2]=dec/act/active cursors, [3]=pad, [4..7]=cn/ca/rn/ra
            // so each turn needs only ONE 32B cudaMemsetAsync and ONE 32B D2H cudaMemcpyAsync.
            d_eval_counts = turn.d_dec_cursor + 4;
            d_cand_rows = turn.d_dec_cursor + 12;
            d_ref_rows = d_cand_rows + g;
            gv_cand = gv;
            gv_cand.dst_total_cands = turn.d_dec_cursor + 10;
            gv_cand.dst_overflow_cnt = turn.d_dec_cursor + 11;
            d_combat_u64 = arena.at<unsigned long long>(o_u64);
            cuda_check(
                cudaHostAlloc(&h_eval_pin, 16U * sizeof(std::uint32_t), cudaHostAllocDefault),
                "eval v71 pin alloc"
            );
        } else {
            h_slot.resize(g);
            h_u8.resize(g * 4U);
            h_off.resize(g);
            h_desc.resize(a * 16U);
            h_logits.resize(a);
            h_act.resize(g);
        }
    }

    ~EvalState() noexcept {
        if (h_eval_pin != nullptr) {
            (void)cudaFreeHost(h_eval_pin);
        }
    }

    EvalState(const EvalState&) = delete;
    EvalState& operator=(const EvalState&) = delete;
    EvalState(EvalState&&) = delete;
    EvalState& operator=(EvalState&&) = delete;
};

void record_combat(EvalState& st, std::size_t du, int bk) {
    const int focal = static_cast<int>(st.h_slot[du]) & 3;
    const auto seat = static_cast<int>(st.h_u8[du]);
    const auto lc = static_cast<int>(st.h_u8[st.g_stride + du]);
    const auto off = static_cast<std::size_t>(st.h_off[du]);
    const auto cr = (off + static_cast<std::size_t>(bk)) * 16U;
    const auto ck = static_cast<int>(st.h_desc[cr + 1U]);
    const auto sr = static_cast<int>(st.h_desc[cr + 2U]);
    SideCombat& sc = st.side[(seat == focal) ? 0U : 1U];
    sc.ron += (ck == 9) ? 1U : 0U;
    sc.tsumo += (ck == 10) ? 1U : 0U;
    if (ck == 9 && sr >= 0 && sr < 4) {
        ++st.side[(((seat + sr) & 3) == focal) ? 0U : 1U].houjuu;
    }
    if (lc <= 1) {
        return;
    }
    unsigned int lf = 0U;
    for (int k = 0; k < lc; ++k) {
        const auto kd = static_cast<int>(st.h_desc[(off + static_cast<std::size_t>(k)) * 16U + 1U]);
        lf |= (kd >= 0 && kd < 13) ? kKindBit[static_cast<std::size_t>(kd)] : 0U;
    }
    sc.tedashi += (ck == 1) ? 1U : 0U;
    sc.tsumogiri += (ck == 2) ? 1U : 0U;
    const std::uint64_t tc = (ck >= 4 && ck <= 6) ? 1U : 0U;
    if ((lf & 12U) == 12U) {
        ++sc.call_opp;
        sc.call_take += tc;
        const auto rid = static_cast<std::size_t>(st.h_u8[3U * st.g_stride + du]);
        const std::size_t rb = std::min<std::size_t>(rid / 2U, 3U);
        ++sc.round_dec[rb];
        sc.round_call[rb] += tc;
        const bool orii = (st.h_u8[2U * st.g_stride + du] & kStepFlagOppRiichi) != 0U;
        sc.orii_opp += orii ? 1U : 0U;
        sc.orii_take += orii ? tc : 0U;
    }
    if ((lf & 3U) == 3U) {
        ++sc.rii_opp;
        sc.rii_take += (ck == 3) ? 1U : 0U;
    }
}

void init_eval_oorasu(EvalState& st, const V71OorasuOptions* opt, cudaStream_t s) {
    if (opt == nullptr || !opt->enabled) {
        return;
    }
    const auto g = static_cast<int>(st.g_stride);
    st.oorasu = std::make_unique<V71OorasuPmcpaRunner>(*opt, g);
    ArenaPlanner p;
    const std::size_t om = p.reserve<mahcu::MahcuOorasuMeta>(st.g_stride, 64U);
    const std::size_t oa = p.reserve<std::uint32_t>(1U, 64U);
    st.oorasu_dev_arena.allocate(p.total_bytes(256U));
    st.oorasu_dev_arena.zero_async(s);
    st.d_oorasu_meta = st.oorasu_dev_arena.at<mahcu::MahcuOorasuMeta>(om);
    st.d_oorasu_any = st.oorasu_dev_arena.at<std::uint32_t>(oa);
    st.h_mahcu_oorasu.resize(st.g_stride);
    st.h_oorasu_meta.resize(st.g_stride);
    st.h_oorasu_off.resize(st.g_stride);
    st.h_oorasu_lc.resize(st.g_stride);
    st.h_oorasu_kind.resize(static_cast<std::size_t>(st.max_acts));
    st.h_oorasu_desc.resize(static_cast<std::size_t>(st.max_acts) * 16U);
    st.h_oorasu_logits.resize(static_cast<std::size_t>(st.max_acts));
}

void copy_mahcu_oorasu_meta(
    std::span<const mahcu::MahcuOorasuMeta> src,
    std::span<V71OorasuDecisionMeta> dst
) noexcept {
    for (std::size_t i = 0U; i < src.size(); ++i) {
        const auto& r = src[i];
        V71OorasuDecisionMeta m{};
        m.valid = r.valid;
        m.is_all_last = r.is_all_last;
        m.seat = r.seat;
        m.dealer = r.dealer;
        m.round_num = r.round_num;
        m.kyotaku = r.kyotaku;
        m.honba = r.honba;
        m.live_wall = r.live_wall;
        m.riichi_accepted = r.riichi_accepted;
        m.can_ron = r.can_ron;
        m.can_tsumo = r.can_tsumo;
        m.ron_target_seat = r.ron_target_seat;
        for (std::size_t p = 0U; p < 4U; ++p) {
            m.init_wind4[p] = r.init_wind4[p];
            m.scores4[p] = r.scores4[p];
        }
        m.ron_pts = r.ron_pts;
        m.ron_pts_ura1 = r.ron_pts_ura1;
        m.tsumo_basic_pts = r.tsumo_basic_pts;
        m.tsumo_basic_ura1 = r.tsumo_basic_ura1;
        m.win_han = r.win_han;
        m.win_fu = r.win_fu;
        m.win_yakuman = r.win_yakuman;
        dst[i] = m;
    }
}

void apply_eval_oorasu_device_logits(
    EvalState& st,
    mahcu::CudaBatch& batch,
    const std::uint32_t* d_rows,
    const kernels::BcV71GatherViews& g,
    float* d_logits_buf,
    int ns,
    int ac,
    cudaStream_t s
) {
    if (!st.oorasu || !st.oorasu->enabled() || ns <= 0 || ac <= 0) {
        return;
    }
    batch.extract_v71_oorasu_meta_async(
        d_rows,
        st.turn.slot,
        st.turn.seat,
        ns,
        st.d_oorasu_meta,
        st.d_oorasu_any,
        s
    );
    std::uint32_t any_al = 0U;
    cp(&any_al, st.d_oorasu_any, sizeof(std::uint32_t), kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "eval v71 oorasu flag sync");
    if (any_al == 0U) {
        return;
    }
    const auto nsu = static_cast<std::size_t>(ns);
    const auto acu = static_cast<std::size_t>(ac);
    cp(st.h_mahcu_oorasu.data(), st.d_oorasu_meta, nsu * sizeof(mahcu::MahcuOorasuMeta), kD2H, s);
    cp(st.h_oorasu_off.data(), g.dst_off, nsu * sizeof(std::uint32_t), kD2H, s);
    cp(st.h_oorasu_lc.data(), g.dst_lc, nsu * sizeof(std::uint8_t), kD2H, s);
    cp(st.h_oorasu_desc.data(), g.dst_desc, acu * 16U, kD2H, s);
    cp(st.h_oorasu_logits.data(), d_logits_buf, acu * sizeof(float), kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "eval v71 oorasu D2H sync");
    copy_mahcu_oorasu_meta(
        std::span<const mahcu::MahcuOorasuMeta>(st.h_mahcu_oorasu.data(), nsu),
        std::span<V71OorasuDecisionMeta>(st.h_oorasu_meta.data(), nsu)
    );
    for (std::size_t k = 0U; k < acu; ++k) {
        st.h_oorasu_kind[k] = static_cast<std::uint8_t>(st.h_oorasu_desc[k * 16U + 1U]);
    }
    const std::size_t n_reranked = st.oorasu->apply_host_logits(
        std::span<const V71OorasuDecisionMeta>(st.h_oorasu_meta.data(), nsu),
        std::span<const std::uint32_t>(st.h_oorasu_off.data(), nsu),
        std::span<const std::uint8_t>(st.h_oorasu_lc.data(), nsu),
        std::span<const std::uint8_t>(st.h_oorasu_kind.data(), acu),
        /*is_action_kind=*/true,
        0U,
        st.h_oorasu_logits.data(),
        s
    );
    if (n_reranked > 0U) {
        cp(d_logits_buf, st.h_oorasu_logits.data(), acu * sizeof(float), kH2D, s);
    }
}

void eval_side_with_model(
    EvalState& st,
    mahcu::CudaBatch& batch,
    const std::vector<std::uint32_t>& rows,
    const V71PolicyParams& model_p,
    V71ForwardWorkspace& ws,
    bool apply_oorasu,
    int ac,
    cudaStream_t s
) {
    if (rows.empty() || ac <= 0) {
        return;
    }
    const int ns = static_cast<int>(rows.size());
    cp(st.d_idx, rows.data(), rows.size() * 4U, kH2D, s);
    kernels::launch_v71_bc_gather_minibatch({ns, 2496, st.max_acts}, st.gv, s);
    const auto& g = st.gv;
    const V71ForwardInputs fi{g.dst_tok_f32, g.dst_desc, g.dst_off, g.dst_lc, nullptr, ns, ac, ac};
    const V71ForwardOutputs fo{st.d_logits, nullptr, nullptr, nullptr};
    st.runner->forward(model_p, ws, fi, fo, s);
    if (apply_oorasu && st.oorasu && st.oorasu->enabled()) {
        apply_eval_oorasu_device_logits(st, batch, st.d_idx, g, st.d_logits, ns, ac, s);
    }
    cp(st.h_logits.data(), st.d_logits, static_cast<std::size_t>(ac) * 4U, kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "eval v71 side sync");
    std::size_t sub = 0U;
    for (const std::uint32_t d : rows) {
        const auto du = static_cast<std::size_t>(d);
        const int lc = static_cast<int>(st.h_u8[st.g_stride + du]);
        int bk = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < lc; ++k) {
            const float z = st.h_logits[sub + static_cast<std::size_t>(k)];
            if (std::isfinite(z) && z > bv) {
                bv = z;
                bk = k;
            }
        }
        sub += static_cast<std::size_t>(lc);
        const auto cr =
            (static_cast<std::size_t>(st.h_off[du]) + static_cast<std::size_t>(bk)) * 16U;
        st.h_act[st.h_slot[du]] = static_cast<std::uint8_t>(st.h_desc[cr]);
        record_combat(st, du, bk);
    }
}

void eval_side(EvalState& st, mahcu::CudaBatch& batch, bool ic, int ac, cudaStream_t s) {
    eval_side_with_model(
        st,
        batch,
        ic ? st.cand_rows : st.ref_rows,
        ic ? *st.cand_p : *st.ref_p,
        ic ? *st.ws_cand : *st.ws_ref,
        ic,
        ac,
        s
    );
}

void run_eval_side_gpu(
    EvalState& st,
    mahcu::CudaBatch& batch,
    const kernels::V71EvalGpuViews& ev,
    bool is_cand,
    int ns,
    int ac,
    cudaStream_t s,
    bool use_cand_lane
) {
    if (ns <= 0 || ac <= 0) {
        return;
    }
    const std::uint32_t* const rows = is_cand ? st.d_cand_rows : st.d_ref_rows;
    kernels::BcV71GatherViews g = use_cand_lane ? st.gv_cand : st.gv;
    g.row_idx = rows;
    kernels::launch_v71_bc_gather_minibatch({ns, 2496, st.max_acts}, g, s);
    float* const logits_buf = use_cand_lane ? st.d_logits_cand : st.d_logits;
    const V71ForwardInputs fi{g.dst_tok_f32, g.dst_desc, g.dst_off, g.dst_lc, nullptr, ns, ac, ac};
    const V71ForwardOutputs fo{logits_buf, nullptr, nullptr, nullptr};
    const V71PolicyParams& pr = is_cand ? *st.cand_p : *st.ref_p;
    V71PolicyRunner* const run = use_cand_lane ? st.runner_cand : st.runner;
    V71SharedForwardWorkspace* const sh = use_cand_lane ? st.sh_ws_cand : st.sh_ws;
    V71RolloutGraphRunner* const gr = use_cand_lane ? st.gr_run_cand : st.gr_run;
    if (sh != nullptr && gr != nullptr && ns <= sh->max_batch() && ac <= sh->max_cands()) {
        gr->forward(*run, pr, *sh, fi, fo, s);
    } else {
        run->forward(pr, is_cand ? *st.ws_cand : *st.ws_ref, fi, fo, s);
    }
    if (is_cand && st.oorasu && st.oorasu->enabled()) {
        apply_eval_oorasu_device_logits(st, batch, rows, g, logits_buf, ns, ac, s);
    }
    kernels::launch_v71_eval_argmax_combat(ev, rows, g.dst_off, g.dst_lc, logits_buf, ns, s);
}

void run_chunk_gpu(EvalState& st, mahcu::CudaBatch& batch, int g, cudaStream_t s) {
    mahcu::DeviceViews views = batch.device_views();
    constexpr std::size_t kCombatElems =
        2U * static_cast<std::size_t>(kernels::kEvalSideCombatSlots);
    cuda_check(
        cudaMemsetAsync(st.d_combat_u64, 0, kCombatElems * sizeof(unsigned long long), s),
        "eval v71 zero combat"
    );
    const kernels::V71EvalGpuViews ev{
        st.turn.d_dec_cursor,
        st.turn.slot,
        st.turn.seat,
        st.turn.legal_count,
        st.turn.step_flags,
        st.turn.round_id,
        st.turn.offsets,
        st.turn.desc_i8,
        views.ext_actions,
        st.d_cand_rows,
        st.d_ref_rows,
        st.d_eval_counts,
        st.d_combat_u64
    };
    const bool dual_lane = (st.s_cand != nullptr) && (st.ev_cand_done != nullptr) &&
        (st.runner_cand != nullptr) && (st.sh_ws_cand != nullptr) && (st.gr_run_cand != nullptr);
    for (int turn = 0; turn < 4096; ++turn) {
        cuda_check(cudaMemsetAsync(st.turn.d_dec_cursor, 0, 32U, s), "eval v71 zero hdr");
        cuda_check(
            cudaMemsetAsync(views.ext_actions, 0, static_cast<std::size_t>(g) * 4U, s),
            "eval v71 zero ext"
        );
        batch.encode_packet_v71_async(st.turn, s);
        kernels::launch_v71_eval_partition(ev, g, s);
        cp(st.h_eval_pin, st.turn.d_dec_cursor, 32U, kD2H, s);
        cuda_check(cudaStreamSynchronize(s), "eval v71 gpu turn sync");
        const int na = static_cast<int>(std::min<std::uint32_t>(st.h_eval_pin[0], st.turn.cap_dec));
        if (na <= 0) {
            break;
        }
        const int cn = static_cast<int>(st.h_eval_pin[4]);
        const int ca = static_cast<int>(st.h_eval_pin[5]);
        const int rn = static_cast<int>(st.h_eval_pin[6]);
        const int ra = static_cast<int>(st.h_eval_pin[7]);
        if (dual_lane && cn > 0 && rn > 0) {
            // Overlap smaller candidate forward (~1/4 of games) on s_cand with reference forward
            // (~3/4 of games) on s; launch ref first so the larger batch hits the GPU immediately.
            run_eval_side_gpu(st, batch, ev, false, rn, ra, s, false);
            run_eval_side_gpu(st, batch, ev, true, cn, ca, st.s_cand, true);
            cuda_check(cudaEventRecord(st.ev_cand_done, st.s_cand), "eval v71 cand done");
            cuda_check(cudaStreamWaitEvent(s, st.ev_cand_done, 0U), "eval v71 wait cand");
        } else {
            run_eval_side_gpu(st, batch, ev, true, cn, ca, s, false);
            run_eval_side_gpu(st, batch, ev, false, rn, ra, s, false);
        }
        batch.step_cohort_async(views.ext_actions, s, true);
    }
    std::array<unsigned long long, kCombatElems> h_c{};
    cp(h_c.data(), st.d_combat_u64, kCombatElems * sizeof(unsigned long long), kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "eval v71 gpu chunk sync");
    for (std::size_t si = 0U; si < 2U; ++si) {
        const unsigned long long* const c = h_c.data() + si * kernels::kEvalSideCombatSlots;
        SideCombat& dst = st.side[si];
        dst.ron += c[0];
        dst.tsumo += c[1];
        dst.houjuu += c[2];
        dst.rii_opp += c[3];
        dst.rii_take += c[4];
        dst.call_opp += c[5];
        dst.call_take += c[6];
        dst.orii_opp += c[7];
        dst.orii_take += c[8];
        dst.tedashi += c[9];
        dst.tsumogiri += c[10];
        for (std::size_t rb = 0U; rb < 4U; ++rb) {
            dst.round_dec[rb] += c[11U + rb];
            dst.round_call[rb] += c[15U + rb];
        }
    }
}

void run_chunk(EvalState& st, mahcu::CudaBatch& batch, int g, cudaStream_t s) {
    if (st.use_gpu_eval) {
        run_chunk_gpu(st, batch, g, s);
        return;
    }
    mahcu::DeviceViews views = batch.device_views();
    std::array<std::uint32_t, 3> cur{};
    for (int turn = 0; turn < 4096; ++turn) {
        cuda_check(cudaMemsetAsync(st.turn.d_dec_cursor, 0, 12U, s), "eval v71 zero cur");
        batch.encode_packet_v71_async(st.turn, s);
        cp(cur.data(), st.turn.d_dec_cursor, 12U, kD2H, s);
        cuda_check(cudaStreamSynchronize(s), "eval v71 cur sync");
        const int na = static_cast<int>(std::min<std::uint32_t>(cur[0], st.turn.cap_dec));
        const int nc = static_cast<int>(std::min<std::uint32_t>(cur[1], st.turn.cap_act));
        if (na <= 0) {
            break;
        }
        const auto nu = static_cast<std::size_t>(na);
        cp(st.h_slot.data(), st.turn.slot, nu * 2U, kD2H, s);
        cp(st.h_u8.data(), st.turn.seat, nu, kD2H, s);
        cp(st.h_u8.data() + st.g_stride, st.turn.legal_count, nu, kD2H, s);
        cp(st.h_u8.data() + 2U * st.g_stride, st.turn.step_flags, nu, kD2H, s);
        cp(st.h_u8.data() + 3U * st.g_stride, st.turn.round_id, nu, kD2H, s);
        cp(st.h_off.data(), st.turn.offsets, nu * 4U, kD2H, s);
        cp(st.h_desc.data(), st.turn.desc_i8, static_cast<std::size_t>(nc) * 16U, kD2H, s);
        cuda_check(cudaStreamSynchronize(s), "eval v71 meta sync");
        std::fill_n(st.h_act.begin(), g, 0);
        st.cand_rows.clear();
        st.ref_rows.clear();
        const bool is_mixed = (st.mixed_ref_p[0] != nullptr);
        if (is_mixed) {
            for (auto& mr : st.mixed_rows) {
                mr.clear();
            }
        }
        int ca = 0;
        int ra = 0;
        std::array<int, 3> ma{0, 0, 0};
        for (int d = 0; d < na; ++d) {
            const auto du = static_cast<std::size_t>(d);
            const auto lc = static_cast<int>(st.h_u8[st.g_stride + du]);
            const auto sl = static_cast<int>(st.h_slot[du]);
            if (lc == 1) {
                const auto cr = static_cast<std::size_t>(st.h_off[du]) * 16U;
                st.h_act[st.h_slot[du]] = static_cast<std::uint8_t>(st.h_desc[cr]);
                record_combat(st, du, 0);
            } else if (lc > 1) {
                const int seat = static_cast<int>(st.h_u8[du]);
                const bool ic = ((sl & 3) == seat);
                if (ic) {
                    st.cand_rows.push_back(static_cast<std::uint32_t>(d));
                    ca += lc;
                } else if (is_mixed) {
                    const int rel = (seat - (sl & 3) + 4) & 3;
                    const int blk = st.mixed_block_base + (sl >> 2);
                    const auto oi = static_cast<std::size_t>(((rel - 1) + blk) % 3);
                    st.mixed_rows[oi].push_back(static_cast<std::uint32_t>(d));
                    ma[oi] += lc;
                } else {
                    st.ref_rows.push_back(static_cast<std::uint32_t>(d));
                    ra += lc;
                }
            }
        }
        eval_side(st, batch, true, ca, s);
        if (is_mixed) {
            for (std::size_t oi = 0U; oi < 3U; ++oi) {
                eval_side_with_model(
                    st,
                    batch,
                    st.mixed_rows[oi],
                    *st.mixed_ref_p[oi],
                    *st.ws_ref,
                    false,
                    ma[oi],
                    s
                );
            }
        } else {
            eval_side(st, batch, false, ra, s);
        }
        cp(views.ext_actions, st.h_act.data(), static_cast<std::size_t>(g) * 4U, kH2D, s);
        batch.step_cohort_async(views.ext_actions, s, true);
    }
    cuda_check(cudaStreamSynchronize(s), "eval v71 chunk sync");
}

struct EvalPartial {
    std::vector<int> rank_sums;
    std::vector<std::array<int, 4>> block_placements;
    std::array<int, 4> seat_totals{};
    std::array<int, 4> placements{};
    std::array<double, 2> score_sum{};
    std::array<std::uint64_t, 2> busts{};
    std::array<SideCombat, 2> side{};

    void merge_from(const EvalPartial& other) {
        rank_sums.insert(rank_sums.end(), other.rank_sums.begin(), other.rank_sums.end());
        block_placements.insert(
            block_placements.end(),
            other.block_placements.begin(),
            other.block_placements.end()
        );
        for (std::size_t i = 0U; i < 4U; ++i) {
            seat_totals[i] += other.seat_totals[i];
            placements[i] += other.placements[i];
        }
        for (std::size_t s = 0U; s < 2U; ++s) {
            score_sum[s] += other.score_sum[s];
            busts[s] += other.busts[s];
            const SideCombat& src = other.side[s];
            SideCombat& dst = side[s];
            dst.ron += src.ron;
            dst.tsumo += src.tsumo;
            dst.houjuu += src.houjuu;
            dst.rii_opp += src.rii_opp;
            dst.rii_take += src.rii_take;
            dst.call_opp += src.call_opp;
            dst.call_take += src.call_take;
            dst.orii_opp += src.orii_opp;
            dst.orii_take += src.orii_take;
            dst.tedashi += src.tedashi;
            dst.tsumogiri += src.tsumogiri;
            for (std::size_t r = 0U; r < 4U; ++r) {
                dst.round_dec[r] += src.round_dec[r];
                dst.round_call[r] += src.round_call[r];
            }
        }
    }
};

void finalize_eval(V71EvalResult& out, const EvalPartial& st, int blocks, std::uint64_t seed) {
    EvalResult& c = out.core;
    c.wall_blocks = blocks;
    c.completed_hanchan = 4 * blocks;
    const auto db = static_cast<double>(blocks);
    const auto cg = static_cast<double>(c.completed_hanchan);
    const double rg = cg * 3.0;
    for (std::size_t f = 0U; f < 4U; ++f) {
        c.rank_by_focal_seat[f] = static_cast<double>(st.seat_totals[f]) / db;
    }
    const int tr = st.seat_totals[0] + st.seat_totals[1] + st.seat_totals[2] + st.seat_totals[3];
    c.candidate_mean_rank = static_cast<double>(tr) / cg;
    c.placements_first_to_fourth = st.placements;
    populate_phoenix_metrics(c, st.block_placements, seed);
    c.rank_delta = (4.0 * c.candidate_mean_rank - 10.0) / 3.0;
    if (blocks >= 2) {
        const auto [lo, hi] = exact_contrast_ci_95(st.rank_sums);
        c.has_ci = true;
        c.ci_low = lo;
        c.ci_high = hi;
    }
    auto rt = [](std::uint64_t n, std::uint64_t d) noexcept {
        return (d > 0U) ? (static_cast<double>(n) / static_cast<double>(d)) : 0.0;
    };
    const SideCombat& s0 = st.side[0];
    const SideCombat& s1 = st.side[1];
    c.has_combat = true;
    c.cand_mean_score = st.score_sum[0] / cg;
    c.ref_mean_score = st.score_sum[1] / rg;
    c.cand_bust_rate = static_cast<double>(st.busts[0]) / cg;
    c.ref_bust_rate = static_cast<double>(st.busts[1]) / rg;
    c.cand_ron_per_game = static_cast<double>(s0.ron) / cg;
    c.ref_ron_per_game = static_cast<double>(s1.ron) / rg;
    c.cand_tsumo_per_game = static_cast<double>(s0.tsumo) / cg;
    c.ref_tsumo_per_game = static_cast<double>(s1.tsumo) / rg;
    c.cand_houjuu_per_game = static_cast<double>(s0.houjuu) / cg;
    c.ref_houjuu_per_game = static_cast<double>(s1.houjuu) / rg;
    c.cand_riichi_rate = rt(s0.rii_take, s0.rii_opp);
    c.ref_riichi_rate = rt(s1.rii_take, s1.rii_opp);
    c.cand_call_rate = rt(s0.call_take, s0.call_opp);
    c.ref_call_rate = rt(s1.call_take, s1.call_opp);
    c.cand_tedashi_frac = rt(s0.tedashi, s0.tedashi + s0.tsumogiri);
    c.ref_tedashi_frac = rt(s1.tedashi, s1.tedashi + s1.tsumogiri);
    out.cand_win_per_game = c.cand_ron_per_game + c.cand_tsumo_per_game;
    out.ref_win_per_game = c.ref_ron_per_game + c.ref_tsumo_per_game;
    out.d_win = out.cand_win_per_game - out.ref_win_per_game;
    out.d_houjuu = c.cand_houjuu_per_game - c.ref_houjuu_per_game;
    out.cand_opp_riichi_call_rate = rt(s0.orii_take, s0.orii_opp);
    out.ref_opp_riichi_call_rate = rt(s1.orii_take, s1.orii_opp);
    for (std::size_t b = 0U; b < 4U; ++b) {
        out.cand_fuuro_by_round[b] = rt(s0.round_call[b], s0.round_dec[b]);
        out.ref_fuuro_by_round[b] = rt(s1.round_call[b], s1.round_dec[b]);
    }
}

void init_mixed_refs(
    EvalState& st,
    const V71PolicyParams& cand_p,
    const std::array<const V71PolicyParams*, 3>& mixed_refs,
    PrecisionMode eval_precision,
    cudaStream_t stream,
    std::array<std::unique_ptr<V71PolicyParams>, 3>& mixed_cp
) {
    for (std::size_t oi = 0U; oi < 3U; ++oi) {
        const V71PolicyParams* src = mixed_refs[oi];
        if (src == nullptr) {
            throw std::invalid_argument("mixed_refs requires 3 non-null opponent models");
        }
        if (!workspace_configs_match(cand_p.config(), src->config())) {
            throw std::invalid_argument("mixed_refs opponent config must match candidate");
        }
        if (src->precision() != eval_precision) {
            mixed_cp[oi] = std::make_unique<V71PolicyParams>(src->config(), eval_precision);
            cp(mixed_cp[oi]->f32_base(), src->f32_base(), src->total_numel() * 4U, kD2D, stream);
            if (eval_precision == PrecisionMode::Bf16Sr) {
                mixed_cp[oi]->sync_bf16_from_f32(false, 0ULL, 0U, stream);
            }
            st.mixed_ref_p[oi] = mixed_cp[oi].get();
        } else {
            st.mixed_ref_p[oi] = src;
        }
    }
}

EvalPartial run_eval_block_range(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int first_block,
    int block_count,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    cudaStream_t stream,
    const V71OorasuOptions* cand_oorasu = nullptr,
    const std::array<const V71PolicyParams*, 3>* mixed_refs = nullptr
) {
    if (block_count <= 0) {
        return {};
    }
    std::unique_ptr<V71PolicyParams> cand_cp;
    std::unique_ptr<V71PolicyParams> ref_cp;
    std::array<std::unique_ptr<V71PolicyParams>, 3> mixed_cp;
    auto ensure = [&](const V71PolicyParams& src, std::unique_ptr<V71PolicyParams>& own) {
        if (src.precision() != eval_precision) {
            own = std::make_unique<V71PolicyParams>(src.config(), eval_precision);
            cp(own->f32_base(), src.f32_base(), src.total_numel() * 4U, kD2D, stream);
            if (eval_precision == PrecisionMode::Bf16Sr) {
                own->sync_bf16_from_f32(false, 0ULL, 0U, stream);
            }
        }
        return own ? static_cast<const V71PolicyParams*>(own.get()) : &src;
    };
    const V71PolicyParams* cand_p = ensure(candidate, cand_cp);
    const V71PolicyParams* ref_p = (&reference == &candidate) ? cand_p : ensure(reference, ref_cp);
    const bool has_mixed = (mixed_refs != nullptr && (*mixed_refs)[0] != nullptr);
    const int max_g = std::min(block_count, cohort_blocks) * 4;
    const int max_a = compute_safe_cand_cap(max_g);
    const bool use_gpu_eval = query_device_profile().is_h100 && !has_mixed;
    EvalState st(max_g, max_a, stream, use_gpu_eval);
    if (has_mixed) {
        init_mixed_refs(st, *cand_p, *mixed_refs, eval_precision, stream, mixed_cp);
    }
    init_eval_oorasu(st, cand_oorasu, stream);
    const bool dif = !workspace_configs_match(cand_p->config(), ref_p->config());

    struct DualLaneGuard {
        cudaStream_t stream = nullptr;
        cudaEvent_t ev = nullptr;

        DualLaneGuard() = default;
        DualLaneGuard(const DualLaneGuard&) = delete;
        DualLaneGuard& operator=(const DualLaneGuard&) = delete;
        DualLaneGuard(DualLaneGuard&&) = delete;
        DualLaneGuard& operator=(DualLaneGuard&&) = delete;

        ~DualLaneGuard() noexcept {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
            }
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
            }
        }
    } dual_guard;

    std::unique_ptr<V71PolicyRunner> runner_cand;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws_cand;
    std::unique_ptr<V71RolloutGraphRunner> gr_run;
    std::unique_ptr<V71RolloutGraphRunner> gr_run_cand;
    std::unique_ptr<V71ForwardWorkspace> ws_cand_own;
    std::unique_ptr<V71ForwardWorkspace> ws_ref_own;

    struct CandSyncGuard {
        const DualLaneGuard* owner = nullptr;

        explicit CandSyncGuard(const DualLaneGuard* p) noexcept : owner(p) {}

        CandSyncGuard(const CandSyncGuard&) = delete;
        CandSyncGuard& operator=(const CandSyncGuard&) = delete;
        CandSyncGuard(CandSyncGuard&&) = delete;
        CandSyncGuard& operator=(CandSyncGuard&&) = delete;

        ~CandSyncGuard() noexcept {
            if (owner != nullptr && owner->stream != nullptr) {
                (void)cudaStreamSynchronize(owner->stream);
            }
        }
    } const cand_sync{&dual_guard};

    if (use_gpu_eval && !dif) {
        constexpr std::array<int, 17>
            kH100Tiers{1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 168, 192, 256, 512, 768, 1024};
        int sh_b = std::max(max_g, 32);
        for (const int t : kH100Tiers) {
            if (t >= sh_b) {
                sh_b = t;
                break;
            }
        }
        const int sh_c = std::max(max_a, compute_safe_cand_cap(sh_b));
        sh_ws = std::make_unique<V71SharedForwardWorkspace>(
            cand_p->config(),
            sh_b,
            sh_c,
            eval_precision,
            false
        );
        gr_run = std::make_unique<V71RolloutGraphRunner>(true);
        st.sh_ws = sh_ws.get();
        st.gr_run = gr_run.get();
        st.ws_cand = &sh_ws->workspace();
        st.ws_ref = &sh_ws->workspace();
        // Zero-copy direct staging into V71SharedForwardWorkspace buffers on Hopper.
        st.gv.dst_tok_f32 = sh_ws->stage_tokens_f32();
        st.gv.dst_desc = sh_ws->stage_desc_i8();
        st.gv.dst_off = sh_ws->stage_offsets();
        st.gv.dst_lc = sh_ws->stage_legal_count();
        st.d_logits = sh_ws->stage_logits_out();

        // Dedicated secondary Hopper stream & runner so candidate (~1/4 games) executes
        // concurrently with reference (~3/4 games) on every eval turn (overrideable via env).
        const char* dual_env = std::getenv("HYDRA3_H100_EVAL_DUAL_LANE");
        const bool enable_dual = (dual_env == nullptr || dual_env[0] != '0');
        if (enable_dual) {
            cuda_check(
                cudaStreamCreateWithFlags(&dual_guard.stream, cudaStreamNonBlocking),
                "eval v71 cand stream"
            );
            cuda_check(
                cudaEventCreateWithFlags(&dual_guard.ev, cudaEventDisableTiming),
                "eval v71 cand event"
            );
            runner_cand = std::make_unique<V71PolicyRunner>(8U * 1024U * 1024U, false);
            runner_cand->cublas().copy_plan_cache_from(runner.cublas());
            sh_ws_cand = std::make_unique<V71SharedForwardWorkspace>(
                cand_p->config(),
                sh_b,
                sh_c,
                eval_precision,
                false
            );
            gr_run_cand = std::make_unique<V71RolloutGraphRunner>(true);
            st.s_cand = dual_guard.stream;
            st.ev_cand_done = dual_guard.ev;
            st.runner_cand = runner_cand.get();
            st.sh_ws_cand = sh_ws_cand.get();
            st.gr_run_cand = gr_run_cand.get();
            st.gv_cand.dst_tok_f32 = sh_ws_cand->stage_tokens_f32();
            st.gv_cand.dst_desc = sh_ws_cand->stage_desc_i8();
            st.gv_cand.dst_off = sh_ws_cand->stage_offsets();
            st.gv_cand.dst_lc = sh_ws_cand->stage_legal_count();
            st.d_logits_cand = sh_ws_cand->stage_logits_out();
        }
    } else {
        ws_cand_own =
            std::make_unique<V71ForwardWorkspace>(cand_p->config(), max_g, max_a, eval_precision);
        ws_ref_own = dif
            ? std::make_unique<V71ForwardWorkspace>(ref_p->config(), max_g, max_a, eval_precision)
            : nullptr;
        st.ws_cand = ws_cand_own.get();
        st.ws_ref = ws_ref_own ? ws_ref_own.get() : ws_cand_own.get();
    }
    if (stream == nullptr) {
        cuda_check(cudaStreamSynchronize(nullptr), "eval v71 init sync");
    }
    st.cand_p = cand_p;
    st.ref_p = ref_p;
    st.runner = &runner;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    const auto mg = static_cast<std::size_t>(max_g);
    std::vector<mahcu::u64> h_seeds(mg);
    std::vector<mahcu::i32> h_sc(mg * 4U);
    std::vector<mahcu::u8> h_rk(mg * 4U);
    std::unique_ptr<mahcu::CudaBatch> batch;
    int batch_g = 0;
    for (int off = 0; off < block_count; off += cohort_blocks) {
        const int cb = std::min(cohort_blocks, block_count - off);
        const int games = cb * 4;
        st.turn.cap_dec = static_cast<std::uint32_t>(games);
        st.turn.cap_act = static_cast<std::uint32_t>(compute_safe_cand_cap(games));
        for (int i = 0; i < cb; ++i) {
            const auto bi = static_cast<std::uint64_t>(first_block) +
                static_cast<std::uint64_t>(off) + static_cast<std::uint64_t>(i);
            const auto w = derive_seed(seed, "v71/eval/wall", bi);
            std::fill_n(&h_seeds[static_cast<std::size_t>(i) * 4U], 4, w);
        }
        if (batch == nullptr || batch_g != games) {
            batch = std::make_unique<mahcu::CudaBatch>(tables, ecfg, games, seed);
            batch_g = games;
        }
        batch->reset_with_host_seeds(h_seeds.data());
        cudaStream_t rs =
            (stream != nullptr) ? stream : static_cast<cudaStream_t>(batch->device_views().stream);
        st.mixed_block_base = first_block + off;
        run_chunk(st, *batch, games, rs);
        batch->download_outcomes(h_sc.data(), h_rk.data());
        for (int i = 0; i < cb; ++i) {
            int rsum = 0;
            std::array<int, 4> bp{};
            for (std::size_t f = 0U; f < 4U; ++f) {
                const auto b4 = (static_cast<std::size_t>(i) * 4U + f) * 4U;
                const int r = static_cast<int>(h_rk[b4 + f]);
                rsum += r;
                st.seat_totals[f] += r;
                if (r >= 1 && r <= 4) {
                    ++st.placements[static_cast<std::size_t>(r - 1)];
                    ++bp[static_cast<std::size_t>(r - 1)];
                }
                for (std::size_t s = 0U; s < 4U; ++s) {
                    const mahcu::i32 pts = h_sc[b4 + s];
                    st.score_sum[(s == f) ? 0U : 1U] += static_cast<double>(pts);
                    st.busts[(s == f) ? 0U : 1U] += (pts < 0) ? 1ULL : 0ULL;
                }
            }
            st.rank_sums.push_back(rsum);
            st.block_placements.push_back(bp);
        }
    }
    EvalPartial out{};
    out.rank_sums = std::move(st.rank_sums);
    out.block_placements = std::move(st.block_placements);
    out.seat_totals = st.seat_totals;
    out.placements = st.placements;
    out.score_sum = st.score_sum;
    out.busts = st.busts;
    out.side = st.side;
    return out;
}

[[nodiscard]] bool same_eval_gpu_arch(int dev_a, int dev_b) noexcept {
    int maj_a = 0;
    int min_a = 0;
    int sm_a = 0;
    int maj_b = 0;
    int min_b = 0;
    int sm_b = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&maj_a, cudaDevAttrComputeCapabilityMajor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_a, cudaDevAttrComputeCapabilityMinor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_a, cudaDevAttrMultiProcessorCount, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&maj_b, cudaDevAttrComputeCapabilityMajor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_b, cudaDevAttrComputeCapabilityMinor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_b, cudaDevAttrMultiProcessorCount, dev_b) == cudaSuccess);
    if (!ok) {
        (void)cudaGetLastError();
        return false;
    }
    return (maj_a == maj_b) && (min_a == min_b) && (sm_a == sm_b);
}

struct ScopedEvalDevice {
    int prev = 0;
    bool active = false;

    ScopedEvalDevice() noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedEvalDevice() noexcept {
        if (active) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedEvalDevice(const ScopedEvalDevice&) = delete;
    ScopedEvalDevice& operator=(const ScopedEvalDevice&) = delete;
    ScopedEvalDevice(ScopedEvalDevice&&) = delete;
    ScopedEvalDevice& operator=(ScopedEvalDevice&&) = delete;
};

struct MultiEvalGpuContext {
    std::vector<int> dev_ids;
    std::vector<cudaStream_t> streams;
    std::vector<std::unique_ptr<V71PolicyRunner>> runners;
    std::vector<std::unique_ptr<V71PolicyParams>> refs;
    std::vector<std::unique_ptr<V71PolicyParams>> cands;

    explicit MultiEvalGpuContext(std::size_t wg)
        : dev_ids(wg), streams(wg, nullptr), runners(wg), refs(wg), cands(wg) {}

    ~MultiEvalGpuContext() noexcept {
        for (std::size_t r = 0U; r < dev_ids.size(); ++r) {
            if (cudaSetDevice(dev_ids[r]) == cudaSuccess) {
                if (streams[r] != nullptr) {
                    (void)cudaStreamSynchronize(streams[r]);
                    (void)cudaStreamDestroy(streams[r]);
                    streams[r] = nullptr;
                }
                runners[r].reset();
                refs[r].reset();
                cands[r].reset();
            }
        }
    }

    MultiEvalGpuContext(const MultiEvalGpuContext&) = delete;
    MultiEvalGpuContext& operator=(const MultiEvalGpuContext&) = delete;
    MultiEvalGpuContext(MultiEvalGpuContext&&) = delete;
    MultiEvalGpuContext& operator=(MultiEvalGpuContext&&) = delete;
};

V71EvalResult run_cmd_eval_v71_multi_gpu(
    const mahcu::Tables& tables,
    const std::filesystem::path& cand_path,
    const std::filesystem::path& ref_path,
    PrecisionMode prec,
    int gpus,
    int blocks,
    int cohort_blocks,
    std::uint64_t seed,
    const V71OorasuOptions* cand_oorasu
) {
    int dev_count = 0;
    cuda_check(cudaGetDeviceCount(&dev_count), "eval v71 device count");
    if (gpus > dev_count) {
        throw std::invalid_argument(
            "v7.1 eval --gpus " + std::to_string(gpus) + " exceeds visible CUDA devices (" +
            std::to_string(dev_count) + ")"
        );
    }
    const ScopedEvalDevice restore_dev;
    const auto wg = static_cast<std::size_t>(gpus);
    const bool same_ckpt = (ref_path == cand_path);
    MultiEvalGpuContext ctx(wg);
    std::vector<std::exception_ptr> init_errs(wg);
    {
        std::vector<std::jthread> init_threads;
        init_threads.reserve(wg);
        for (std::size_t r = 0U; r < wg; ++r) {
            ctx.dev_ids[r] = static_cast<int>(r);
            init_threads.emplace_back([&, r] {
                try {
                    cuda_check(cudaSetDevice(ctx.dev_ids[r]), "eval v71 multi init set dev");
                    cuda_check(
                        cudaStreamCreateWithFlags(&ctx.streams[r], cudaStreamNonBlocking),
                        "eval v71 multi stream"
                    );
                    ctx.cands[r] =
                        load_v71_checkpoint_new(cand_path, prec, nullptr, ctx.streams[r]);
                    if (!same_ckpt) {
                        ctx.refs[r] =
                            load_v71_checkpoint_new(ref_path, prec, nullptr, ctx.streams[r]);
                    }
                    ctx.runners[r] =
                        std::make_unique<V71PolicyRunner>(query_device_profile().cublas_ws_bytes);
                    cuda_check(cudaStreamSynchronize(ctx.streams[r]), "eval v71 multi init sync");
                } catch (...) {
                    init_errs[r] = std::current_exception();
                }
            });
        }
    }
    for (const auto& ep : init_errs) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    std::vector<const V71PolicyParams*> cand_ptrs(wg);
    std::vector<const V71PolicyParams*> ref_ptrs(wg);
    std::vector<V71PolicyRunner*> run_ptrs(wg);
    for (std::size_t r = 0U; r < wg; ++r) {
        cand_ptrs[r] = ctx.cands[r].get();
        ref_ptrs[r] = same_ckpt ? ctx.cands[r].get() : ctx.refs[r].get();
        run_ptrs[r] = ctx.runners[r].get();
    }
    return evaluate_v71_paired_multi_gpu(
        tables,
        cand_ptrs,
        ref_ptrs,
        run_ptrs,
        ctx.dev_ids,
        blocks,
        seed,
        prec,
        cohort_blocks,
        ctx.streams,
        cand_oorasu
    );
}

}  // namespace

V71EvalResult evaluate_v71_paired_gpu(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    cudaStream_t stream,
    const V71OorasuOptions* cand_oorasu
) {
    if (blocks <= 0 || cohort_blocks <= 0) {
        throw std::invalid_argument("evaluate_v71_paired_gpu requires positive blocks and cohort");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const EvalPartial partial = run_eval_block_range(
        tables,
        candidate,
        reference,
        runner,
        0,
        blocks,
        seed,
        eval_precision,
        cohort_blocks,
        stream,
        cand_oorasu
    );
    V71EvalResult out{};
    finalize_eval(out, partial, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

V71EvalResult evaluate_v71_paired_multi_gpu(
    const mahcu::Tables& tables,
    std::span<const V71PolicyParams* const> candidates,
    std::span<const V71PolicyParams* const> references,
    std::span<V71PolicyRunner* const> runners,
    std::span<const int> device_ids,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    std::span<const cudaStream_t> streams,
    const V71OorasuOptions* cand_oorasu
) {
    if (blocks <= 0 || cohort_blocks <= 0) {
        throw std::invalid_argument(
            "evaluate_v71_paired_multi_gpu requires positive blocks and cohort"
        );
    }
    const std::size_t world = device_ids.size();
    if (world == 0U || candidates.size() != world || references.size() != world ||
        runners.size() != world || (!streams.empty() && streams.size() != world)) {
        throw std::invalid_argument("evaluate_v71_paired_multi_gpu mismatched rank span sizes");
    }
    for (std::size_t r = 0U; r < world; ++r) {
        if (candidates[r] == nullptr || references[r] == nullptr || runners[r] == nullptr) {
            throw std::invalid_argument("evaluate_v71_paired_multi_gpu null rank dependency");
        }
    }
    if (world == 1U) {
        const ScopedEvalDevice dev_guard;
        cuda_check(cudaSetDevice(device_ids[0]), "eval v71 multi set dev 0");
        return evaluate_v71_paired_gpu(
            tables,
            *candidates[0],
            *references[0],
            *runners[0],
            blocks,
            seed,
            eval_precision,
            cohort_blocks,
            streams.empty() ? nullptr : streams[0],
            cand_oorasu
        );
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        const ScopedEvalDevice pre_copy_dev;
        for (std::size_t r = 1U; r < world; ++r) {
            if (same_eval_gpu_arch(device_ids[0], device_ids[r])) {
                cuda_check(cudaSetDevice(device_ids[r]), "eval v71 multi copy plan dev");
                runners[r]->cublas().copy_plan_cache_from(runners[0]->cublas());
            }
        }
    }
    std::vector<EvalPartial> partials(world);
    std::vector<std::exception_ptr> errs(world);
    {
        std::vector<std::jthread> threads;
        threads.reserve(world);
        for (std::size_t r = 0U; r < world; ++r) {
            const auto bu = static_cast<std::size_t>(blocks);
            const int start_b = static_cast<int>((bu * r) / world);
            const int end_b = static_cast<int>((bu * (r + 1U)) / world);
            const int cnt_b = end_b - start_b;
            if (cnt_b <= 0) {
                continue;
            }
            cudaStream_t st = streams.empty() ? nullptr : streams[r];
            threads.emplace_back([&, r, start_b, cnt_b, st] {
                try {
                    cuda_check(cudaSetDevice(device_ids[r]), "eval v71 multi set dev");
                    partials[r] = run_eval_block_range(
                        tables,
                        *candidates[r],
                        *references[r],
                        *runners[r],
                        start_b,
                        cnt_b,
                        seed,
                        eval_precision,
                        cohort_blocks,
                        st,
                        cand_oorasu
                    );
                } catch (...) {
                    errs[r] = std::current_exception();
                }
            });
        }
    }
    for (const auto& ep : errs) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    EvalPartial merged{};
    merged.rank_sums.reserve(static_cast<std::size_t>(blocks));
    merged.block_placements.reserve(static_cast<std::size_t>(blocks));
    for (const auto& part : partials) {
        merged.merge_from(part);
    }
    V71EvalResult out{};
    finalize_eval(out, merged, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

bool should_dispatch_v71_eval(const std::vector<std::string>& args) {
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71" || a == "--arch=v7.1" ||
            (a == "--arch" && i + 1U < args.size() && args[i + 1U] == "v7.1") ||
            (!a.starts_with('-') && is_v71_checkpoint(a))) {
            return true;
        }
    }
    return false;
}

namespace {

void append_csv_ckpts(std::string_view csv, std::vector<std::string>& dst) {
    std::size_t pos = 0U;
    while (pos < csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::string_view tok =
            (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!tok.empty()) {
            dst.emplace_back(tok);
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }
}

bool try_parse_rung1_eval_flag(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::filesystem::path& priv_cp,
    V71Rung1SearchConfig& r1
) {
    const std::string_view a = args[i];
    auto ps = [&](std::string_view f) -> std::string_view {
        return (i + 1U < args.size()) ? std::string_view(args[++i])
                                      : throw std::invalid_argument("missing " + std::string(f));
    };
    auto pf = [&](std::string_view f) {
        const std::string_view s = ps(f);
        float v = 0.0F;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (s.empty() || ec != std::errc{} || p != s.data() + s.size() || !std::isfinite(v) ||
            v < 0.0F) {
            throw std::invalid_argument("bad float: " + std::string(f));
        }
        return v;
    };
    auto pu = [&](std::string_view f) {
        const std::string_view s = ps(f);
        std::uint64_t v = 0ULL;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        return (!s.empty() && ec == std::errc{} && p == s.data() + s.size())
            ? v
            : throw std::invalid_argument("bad uint: " + std::string(f));
    };
    if (a == "--rung1-search") {
        r1.enabled = true;
    } else if (a == "--priv-ckpt") {
        priv_cp = ps(a);
    } else if (a == "--vrpo-q-ckpt") {
        r1.vrpo_q_ckpt = std::string(ps(a));
    } else if (a == "--search-vrpo-weight") {
        r1.vrpo_q_weight = pf(a);
    } else if (a == "--search-plies") {
        r1.max_orbit_plies = static_cast<int>(pu(a));
    } else if (a == "--search-hero-turns") {
        r1.search_hero_turns = static_cast<int>(pu(a));
    } else if (a == "--search-s2-hero-turns") {
        r1.stage2_hero_turns = static_cast<int>(pu(a));
    } else if (a == "--search-s2-plies") {
        r1.stage2_max_plies = static_cast<int>(pu(a));
    } else if (a == "--search-anytime-rounds") {
        r1.anytime_rounds = std::max(1, static_cast<int>(pu(a)));
    } else if (a == "--search-budget-ms") {
        r1.budget_ms = pf(a);
    } else if (a == "--search-sir-mix") {
        r1.sir_prior_mix = pf(a);
    } else if (a == "--search-magnet-ckpt") {
        r1.magnet_ckpt = std::string(ps(a));
    } else if (a == "--search-magnet-alpha") {
        r1.magnet_alpha = pf(a);
    } else if (a == "--search-risk-beta") {
        r1.risk_beta = pf(a);
    } else if (a == "--search-sepot-styles") {
        r1.enable_sepot_styles = true;
    } else if (a == "--search-crn-opp-groups") {
        r1.crn_opp_groups = true;
    } else if (a == "--search-sepot-bias") {
        r1.sepot_bias = pf(a);
    } else if (a == "--search-s1-multi-opp") {
        r1.stage1_multi_opp = true;
    } else if (a == "--search-sh-plies") {
        r1.stage1_max_plies = static_cast<int>(pu(a));
    } else if (a == "--search-abd-hero-matrix") {
        r1.enable_abd_hero_matrix = true;
    } else if (a == "--search-riichi-exact-settle") {
        r1.riichi_exact_settle = true;
    } else if (a == "--search-no-riichi-upgrade") {
        r1.no_riichi_upgrade = true;
    } else if (a == "--search-minimax-opp-tol") {
        r1.minimax_opp_tol = pf(a);
    } else if (a == "--search-mixed-opp-seats") {
        r1.mixed_opp_seats = true;
    } else if (a == "--search-hero-cont-ckpts") {
        append_csv_ckpts(ps(a), r1.hero_cont_ckpts);
    } else if (a == "--search-obscuro-purify") {
        r1.obscuro_purify = true;
    } else if (a == "--search-opp-ckpts") {
        append_csv_ckpts(ps(a), r1.opp_ckpts);
    } else if (a == "--search-exact-endgame-wall") {
        r1.exact_endgame_wall = static_cast<int>(pu(a));
    } else if (a == "--search-sh-worlds") {
        r1.stage1_worlds = static_cast<int>(pu(a));
    } else if (a == "--search-sh-cands") {
        r1.stage1_candidates = static_cast<int>(pu(a));
    } else if (a == "--search-sh-z") {
        r1.stage1_ucb_z = pf(a);
    } else if (a == "--search-sh-gap") {
        r1.stage1_logit_gap = pf(a);
    } else if (a == "--search-sir-riichi") {
        r1.enable_sir_riichi = true;
    } else if (a == "--search-sir-tedashi") {
        r1.enable_sir_tedashi = true;
    } else if (a == "--search-mcmc-steps") {
        r1.mcmc_steps = static_cast<int>(pu(a));
    } else if (a == "--search-mcmc-tedashi") {
        r1.mcmc_tedashi = true;
    } else if (a == "--search-mcmc-anchor") {
        r1.mcmc_anchor_frac = pf(a);
    } else if (a == "--search-riichi-only") {
        r1.riichi_only = true;
    } else if (a == "--search-public-leaf-blend") {
        r1.public_leaf_blend = pf(a);
    } else if (a == "--search-opp-temp") {
        r1.rollout_opp_temp = pf(a);
    } else if (a == "--search-tactical-only") {
        r1.tactical_only = true;
    } else if (a == "--search-worlds") {
        r1.num_worlds = static_cast<int>(pu(a));
    } else if (a == "--search-cands") {
        r1.max_candidates = static_cast<int>(pu(a));
    } else if (a == "--search-voi") {
        r1.voi_z_thresh = pf(a);
    } else if (a == "--search-tau") {
        r1.tau_search = pf(a);
    } else if (a == "--search-margin") {
        r1.sparta_margin_pt = pf(a);
    } else if (a == "--search-z") {
        r1.sparta_z = pf(a);
    } else if (a == "--search-no-rollout") {
        r1.enable_1orbit_rollout = false;
    } else if (a == "--search-no-sashikomi") {
        r1.enable_oorasu_sashikomi = false;
    } else {
        return false;
    }
    return true;
}

V71EvalResult run_cmd_eval_v71_mixed(
    const mahcu::Tables& tables,
    const std::filesystem::path& cand_path,
    const std::vector<std::string>& mixed_paths,
    PrecisionMode pr,
    int blocks,
    int cohort_blocks,
    std::uint64_t seed,
    const V71OorasuOptions* cand_oorasu
) {
    if (mixed_paths.size() != 3U) {
        throw std::invalid_argument("--mixed-opps requires exactly 3 comma-separated checkpoints");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto cand = load_v71_checkpoint_new(cand_path, pr);
    std::array<std::unique_ptr<V71PolicyParams>, 3> opps;
    std::array<const V71PolicyParams*, 3> opp_ptrs{};
    for (std::size_t i = 0U; i < 3U; ++i) {
        opps[i] = load_v71_checkpoint_new(mixed_paths[i], pr);
        opp_ptrs[i] = opps[i].get();
    }
    V71PolicyRunner runner;
    const EvalPartial partial = run_eval_block_range(
        tables,
        *cand,
        *opps[0],
        runner,
        0,
        blocks,
        seed,
        pr,
        cohort_blocks,
        nullptr,
        cand_oorasu,
        &opp_ptrs
    );
    V71EvalResult out{};
    finalize_eval(out, partial, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

void print_eval_v71_json(
    PrecisionMode pr,
    const V71EvalResult& ev,
    bool rung1_enabled,
    const V71Rung1SearchStats& r1_stats
) {
    const EvalResult& r = ev.core;
    std::print(R"({{"event":"eval_v71","arch":"v7.1","precision":"{}")", precision_mode_name(pr));
    std::print(R"(,"wall_blocks":{},"completed_hanchan":{})", r.wall_blocks, r.completed_hanchan);
    std::print(R"(,"mean_rank":{:.6f},"rank_delta":{:.6f})", r.candidate_mean_rank, r.rank_delta);
    std::print(R"(,"ci_low":{:.6f},"ci_high":{:.6f})", r.ci_low, r.ci_high);
    std::print(R"(,"d_star":{:.6f},"delta_pt_10d":{:.6f})", r.d_star_phoenix, r.delta_pt_10d);
    std::print(R"(,"d_win":{:.6f},"d_houjuu":{:.6f})", ev.d_win, ev.d_houjuu);
    std::print(R"(,"riichi_rate":{:.6f},"call_rate":{:.6f})", r.cand_riichi_rate, r.cand_call_rate);
    std::print(
        R"(,"cand_fuuro_by_round":[{:.6f},{:.6f},{:.6f},{:.6f}])",
        ev.cand_fuuro_by_round[0],
        ev.cand_fuuro_by_round[1],
        ev.cand_fuuro_by_round[2],
        ev.cand_fuuro_by_round[3]
    );
    std::print(
        R"(,"ref_fuuro_by_round":[{:.6f},{:.6f},{:.6f},{:.6f}])",
        ev.ref_fuuro_by_round[0],
        ev.ref_fuuro_by_round[1],
        ev.ref_fuuro_by_round[2],
        ev.ref_fuuro_by_round[3]
    );
    if (rung1_enabled) {
        std::print(
            R"(,"rung1_turns":{},"rung1_voi_exits":{},"rung1_oorasu_win":{},"rung1_sashikomi":{})",
            r1_stats.total_turns,
            r1_stats.voi_early_exits,
            r1_stats.oorasu_win_turns,
            r1_stats.oorasu_sashikomi_turns
        );
        const double mcmc_acc = (r1_stats.mcmc_proposals > 0U)
            ? (static_cast<double>(r1_stats.mcmc_accepts) /
               static_cast<double>(r1_stats.mcmc_proposals))
            : 0.0;
        std::print(
            R"(,"rung1_rollouts":{},"rung1_sh_exits":{},"rung1_sir_turns":{},"rung1_mcmc_turns":{},"rung1_mcmc_acc":{:.3f},"rung1_overrides":{},"rung1_vetoes":{},"rung1_ms":{:.2f})",
            r1_stats.rollout_turns,
            r1_stats.sh_early_exits,
            r1_stats.sir_reweighted_turns,
            r1_stats.mcmc_turns,
            mcmc_acc,
            r1_stats.sparta_overrides,
            r1_stats.sparta_vetoes,
            r1_stats.total_ms
        );
    }
    std::println(R"(,"elapsed_ms":{:.2f}}})", r.elapsed_ms);
    (void)std::fflush(stdout);
}

}  // namespace

int cmd_eval_v71(const std::vector<std::string>& args) {
    struct Opts {
        std::filesystem::path cp, rp, priv_cp;
        std::vector<std::string> mixed_opps;
        std::string td = "mahcu/assets";
        PrecisionMode pr = PrecisionMode::Fp32;
        int bl = 4, cb = 64, gpus = 1;
        std::uint64_t sd = 1ULL;
        V71OorasuOptions oorasu{};
        V71Rung1SearchConfig rung1{};
    } o{};

    auto ps = [&](std::size_t& i, std::string_view f) -> std::string_view {
        return (i + 1U < args.size()) ? std::string_view(args[++i])
                                      : throw std::invalid_argument("missing " + std::string(f));
    };
    auto pf = [&](std::size_t& i, std::string_view f) {
        const std::string_view s = ps(i, f);
        float v = 0.0F;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (s.empty() || ec != std::errc{} || p != s.data() + s.size() || !std::isfinite(v) ||
            v < 0.0F) {
            throw std::invalid_argument("bad float: " + std::string(f));
        }
        return v;
    };
    auto pu = [&](std::size_t& i, std::string_view f) {
        const std::string_view s = ps(i, f);
        std::uint64_t v = 0ULL;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        return (!s.empty() && ec == std::errc{} && p == s.data() + s.size())
            ? v
            : throw std::invalid_argument("bad uint: " + std::string(f));
    };
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--arch") {
            const std::string_view val = ps(i, a);
            if (val != "v7.1") {
                throw std::invalid_argument(
                    "unsupported --arch for v7.1 eval (expected v7.1): " + std::string(val)
                );
            }
            continue;
        }
        if (a == "--v71" || a == "--arch=v7.1") {
            continue;
        }
        if (a == "--candidate" || a == "--a" || a == "--ckpt" || a == "--reference" || a == "--b") {
            ((a == "--reference" || a == "--b") ? o.rp : o.cp) = ps(i, a);
        } else if (a == "--blocks" || a == "--cohort") {
            (a == "--blocks" ? o.bl : o.cb) = static_cast<int>(pu(i, a));
        } else if (a == "--gpus") {
            o.gpus = static_cast<int>(pu(i, a));
            if (o.gpus < 1) {
                throw std::invalid_argument("--gpus must be >= 1");
            }
        } else if (a == "--seed") {
            o.sd = pu(i, a);
        } else if (a == "--precision") {
            const std::string_view p = ps(i, a);
            o.pr = (p == "fp32")                  ? PrecisionMode::Fp32
                : (p == "tf32")                   ? PrecisionMode::Tf32
                : (p == "bf16_sr" || p == "bf16") ? PrecisionMode::Bf16Sr
                                                  : throw std::invalid_argument("bad --precision");
        } else if (a == "--tables") {
            o.td = std::string(ps(i, a));
        } else if (a == "--oorasu-pmcpa") {
            o.oorasu.enabled = true;
        } else if (a == "--oorasu-tau") {
            o.oorasu.tau_al = pf(i, a);
            o.rung1.oorasu_tau = o.oorasu.tau_al;
        } else if (a == "--oorasu-lambda") {
            o.oorasu.ppo_lambda = pf(i, a);
            o.rung1.ppo_lambda = o.oorasu.ppo_lambda;
        } else if (a == "--oorasu-grp") {
            o.oorasu.grp_path = std::string(ps(i, a));
            o.rung1.grp_path = o.oorasu.grp_path;
        } else if (a == "--mixed-opps") {
            append_csv_ckpts(ps(i, a), o.mixed_opps);
        } else if (try_parse_rung1_eval_flag(args, i, o.priv_cp, o.rung1)) {
            continue;
        } else if (!a.starts_with('-') && (o.cp.empty() || o.rp.empty())) {
            (o.cp.empty() ? o.cp : o.rp) = a;
        } else {
            throw std::invalid_argument("invalid v7.1 eval argument: " + std::string(a));
        }
    }
    if (o.cp.empty() || (o.rp.empty() && o.mixed_opps.empty())) {
        throw std::invalid_argument("v7.1 eval requires --candidate and --reference checkpoints");
    }
    mahcu::TableSet tables{};
    if (std::string err; !mahcu::load_tables(o.td, tables, err)) {
        throw std::runtime_error("failed to load MahCu tables from " + o.td + ": " + err);
    }
    V71EvalResult ev{};
    V71Rung1SearchStats r1_stats{};
    const V71OorasuOptions* oorasu_ptr = o.oorasu.enabled ? &o.oorasu : nullptr;
    if (!o.mixed_opps.empty()) {
        ev = run_cmd_eval_v71_mixed(
            tables.view,
            o.cp,
            o.mixed_opps,
            o.pr,
            o.bl,
            o.cb,
            o.sd,
            oorasu_ptr
        );
    } else if (o.rung1.enabled) {
        const bool needs_priv_grp = (o.rung1.enable_1orbit_rollout || !o.rung1.vrpo_q_ckpt.empty());
        if (needs_priv_grp && !o.priv_cp.empty() && o.rung1.grp_path.empty()) {
            throw std::invalid_argument(
                "v7.1 eval --rung1-search --priv-ckpt requires --oorasu-grp for residual critic "
                "kyoku_start_p4 calibration"
            );
        }
        o.rung1.precision = o.pr;
        auto cand = load_v71_checkpoint_new(o.cp, o.pr);
        auto ref = (o.rp == o.cp) ? nullptr : load_v71_checkpoint_new(o.rp, o.pr);
        auto priv = o.priv_cp.empty() ? nullptr : load_v71_checkpoint_new(o.priv_cp, o.pr);
        ev = evaluate_v71_rung1_paired(
            tables.view,
            *cand,
            priv.get(),
            ref ? *ref : *cand,
            o.rung1,
            o.bl,
            o.sd,
            o.cb,
            nullptr,
            &r1_stats
        );
    } else if (o.gpus <= 1) {
        auto cand = load_v71_checkpoint_new(o.cp, o.pr);
        auto ref = (o.rp == o.cp) ? nullptr : load_v71_checkpoint_new(o.rp, o.pr);
        V71PolicyRunner runner;
        ev = evaluate_v71_paired_gpu(
            tables.view,
            *cand,
            ref ? *ref : *cand,
            runner,
            o.bl,
            o.sd,
            o.pr,
            o.cb,
            nullptr,
            oorasu_ptr
        );
    } else {
        ev = run_cmd_eval_v71_multi_gpu(
            tables.view,
            o.cp,
            o.rp,
            o.pr,
            o.gpus,
            o.bl,
            o.cb,
            o.sd,
            oorasu_ptr
        );
    }
    print_eval_v71_json(o.pr, ev, o.rung1.enabled && o.mixed_opps.empty(), r1_stats);
    return 0;
}
}  // namespace hydra3::v71
