#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "evaluator_v71_internal.hpp"
#include "hydra3/evaluator.hpp"

namespace hydra3::v71::eval_detail {
namespace {

constexpr std::array<unsigned int, 13> kKindBit{8U, 1U, 1U, 2U, 4U, 4U, 4U, 0U, 0U, 0U, 0U, 0U, 0U};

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

}  // namespace

EvalState::EvalState(int g_cap, int a_cap, cudaStream_t s, bool gpu_eval)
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

EvalState::~EvalState() noexcept {
    if (h_eval_pin != nullptr) {
        (void)cudaFreeHost(h_eval_pin);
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

void EvalPartial::merge_from(const EvalPartial& other) {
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

}  // namespace hydra3::v71::eval_detail
