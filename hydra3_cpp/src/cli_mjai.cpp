#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "cli_mjai_encode.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/mjai_rung1_bridge.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/tables_io.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

namespace {

#ifdef HYDRA3_HAS_BC_RUST

using namespace mjai_detail;

struct MjaiServer {
    ServeOptions opt;
    bool is_v71 = false;
    bool h100_fast = false;
    std::size_t tok_elems = kTokElemsV7;
    std::size_t max_cand = kMaxCandV7;
    std::unique_ptr<H3MjaiSession, SessionDel> session;
    std::unique_ptr<MjaiShardEncoderPool> enc_pool;
    std::unique_ptr<PolicyParams> params;
    std::unique_ptr<PolicyForwardWorkspace> ws;
    std::unique_ptr<PolicyRunner> runner;
    std::unique_ptr<v71::V71PolicyParams> v71_params;
    std::unique_ptr<v71::V71ForwardWorkspace> v71_ws;
    std::unique_ptr<v71::V71SharedForwardWorkspace> v71_sh_ws;
    CudaStreamGuard serve_stream;
    std::unique_ptr<v71::V71RolloutGraphRunner> v71_gr_run;
    std::unique_ptr<v71::V71PolicyRunner> v71_runner;
    std::unique_ptr<v71::V71OorasuPmcpaRunner> oorasu_runner;
    mahcu::TableSet rung1_tables{};
    std::unique_ptr<v71::V71PolicyParams> v71_priv_params;
    std::unique_ptr<v71::V71Rung1SearchRunner> rung1_searcher;
    GpuArena arena;
    float* d_tf = nullptr;
    __nv_bfloat16* d_tb = nullptr;
    std::int8_t* d_ds = nullptr;
    std::uint32_t* d_of = nullptr;
    std::uint8_t* d_lg = nullptr;
    float* d_lo = nullptr;
    float* d_b1 = nullptr;
    float* d_b2a = nullptr;
    float* d_b2b = nullptr;
    std::vector<std::uint16_t> h_t16;
    std::vector<float> h_t32;
    std::vector<std::int8_t> h_ds;
    std::vector<std::int8_t> h_ds_scratch;
    std::vector<std::uint32_t> h_of;
    std::vector<std::uint8_t> h_lg;
    std::vector<float> h_lo;
    std::vector<float> h_b1;
    std::vector<float> h_b2a;
    std::vector<float> h_b2b;
    std::uint64_t rung1_turn_seq = 0ULL;
    std::unique_ptr<PinnedBuffer<std::uint16_t>> h_t16_pin;
    std::unique_ptr<PinnedBuffer<std::int8_t>> h_ds_pin;
    std::unique_ptr<PinnedBuffer<std::uint32_t>> h_of_pin;
    std::unique_ptr<PinnedBuffer<std::uint8_t>> h_lg_pin;
    std::unique_ptr<PinnedBuffer<float>> h_lo_pin;
    std::vector<std::uint8_t> h_ai;
    std::vector<v71::V71OorasuDecisionMeta> h_oorasu;
    std::vector<std::uint8_t> slots;
    std::uint64_t rng = 1ULL;

    explicit MjaiServer(ServeOptions o);

    ~MjaiServer() {
        if (serve_stream.get() != nullptr) {
            (void)cudaStreamSynchronize(serve_stream.get());
            v71_gr_run.reset();
            serve_stream.reset();
        }
    }

    MjaiServer(const MjaiServer&) = delete;
    MjaiServer& operator=(const MjaiServer&) = delete;
    MjaiServer(MjaiServer&&) = delete;
    MjaiServer& operator=(MjaiServer&&) = delete;

    [[nodiscard]] H3MjaiSession* slot_session(std::uint32_t slot) const noexcept {
        return enc_pool ? enc_pool->shard_session(slot) : session.get();
    }

    void reset_slot(std::uint32_t slot, std::uint8_t pid) {
        if (h3_mjai_session_reset_game(slot_session(slot), slot, pid) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        if (rung1_searcher) {
            rung1_searcher->clear_ponder_slot(slot);
        }
        if (slot >= slots.size()) {
            slots.resize(static_cast<std::size_t>(slot) + 1U, kUnsetSeat);
        }
        slots[slot] = pid;
    }

    void apply_oorasu_rerank(
        std::span<const StateReq> stv,
        const std::uint32_t* of_base,
        const std::uint8_t* lg_base,
        float* lo_base
    );
    std::uint8_t maybe_rung1_override(
        std::size_t i,
        std::uint32_t slot,
        std::uint8_t fallback_aid,
        const float* lo_base,
        const std::int8_t* ds_base,
        const std::uint32_t* of_base,
        const std::uint8_t* lg_base
    );
    void react_chunk(std::span<const StateReq> stv, bool first_chunk, std::string& out);
    bool handle_line(std::string_view line);
};

MjaiServer::MjaiServer(ServeOptions o)
    : opt(std::move(o)),
      is_v71(v71::is_v71_checkpoint(opt.ckpt_path)),
      h100_fast(is_v71 && !opt.rung1.enabled && mjai_h100_fast_enabled()),
      tok_elems(is_v71 ? kTokElemsV71 : kTokElemsV7),
      max_cand(is_v71 ? kMaxCandV71 : kMaxCandV7),
      h_t16(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * tok_elems)),
      h_t32((!h100_fast && (is_v71 || opt.use_fp32)) ? h_t16.size() : 0U),
      h_ds(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * max_cand * kActStride)),
      h_of(h100_fast ? 0U : static_cast<std::size_t>(opt.max_batch)),
      h_lg(h100_fast ? 0U : static_cast<std::size_t>(opt.max_batch)),
      h_lo(h100_fast ? 0U : (static_cast<std::size_t>(opt.max_batch) * max_cand)),
      h_ai(static_cast<std::size_t>(opt.max_batch) * max_cand),
      rng(opt.seed) {
    const auto mb_u = static_cast<std::size_t>(opt.max_batch);
    if (is_v71) {
        if (opt.use_fp8) {
            throw std::invalid_argument("v7.1 mjai-serve requires fp32, tf32, or bf16_sr");
        }
        const char* assets = opt.assets_dir.empty() ? nullptr : opt.assets_dir.c_str();
        if (h100_fast) {
            enc_pool = std::make_unique<MjaiShardEncoderPool>(assets);
            h_ds_scratch.resize(mb_u * max_cand * kActStride);
        } else {
            session.reset(h3_mjai_session_new_v71(assets));
        }
        v71_params = v71::load_v71_checkpoint_new(opt.ckpt_path, opt.v71_prec, nullptr, nullptr);
        v71_runner = std::make_unique<v71::V71PolicyRunner>(32U * 1024U * 1024U, false);
        if (opt.rung1.enabled) {
            std::string tbl_err;
            if (!mahcu::load_tables(opt.assets_dir, rung1_tables, tbl_err)) {
                throw std::runtime_error("mjai-serve rung1 tables load failed: " + tbl_err);
            }
            if (!opt.priv_ckpt.empty()) {
                v71_priv_params =
                    v71::load_v71_checkpoint_new(opt.priv_ckpt, opt.v71_prec, nullptr, nullptr);
            }
            rung1_searcher = std::make_unique<v71::V71Rung1SearchRunner>(
                rung1_tables.view,
                *v71_params,
                v71_priv_params.get(),
                opt.rung1,
                nullptr
            );
            if (v71_params->config().enable_belief_heads) {
                h_b1.resize(mb_u * 34U * 4U);
                h_b2a.resize(mb_u * 3U);
                h_b2b.resize(mb_u * 3U * 34U);
            }
        } else if (opt.oorasu.enabled) {
            oorasu_runner = std::make_unique<v71::V71OorasuPmcpaRunner>(opt.oorasu, opt.max_batch);
            h_oorasu.resize(mb_u);
        }
        if (h100_fast) {
            serve_stream.create_nonblocking("mjai h100 stream");
            v71_sh_ws = std::make_unique<v71::V71SharedForwardWorkspace>(
                v71_params->config(),
                opt.max_batch,
                opt.max_batch * v71::kNumActionsV71,
                opt.v71_prec,
                /*support_priv_critic=*/false
            );
            v71_gr_run = std::make_unique<v71::V71RolloutGraphRunner>(/*enable_graphs=*/true);
            h_t16_pin = std::make_unique<PinnedBuffer<std::uint16_t>>(mb_u * tok_elems);
            h_ds_pin = std::make_unique<PinnedBuffer<std::int8_t>>(mb_u * max_cand * kActStride);
            h_of_pin = std::make_unique<PinnedBuffer<std::uint32_t>>(mb_u);
            h_lg_pin = std::make_unique<PinnedBuffer<std::uint8_t>>(mb_u);
            h_lo_pin = std::make_unique<PinnedBuffer<float>>(mb_u * max_cand);
        } else {
            v71_ws = std::make_unique<v71::V71ForwardWorkspace>(
                v71_params->config(),
                opt.max_batch,
                opt.max_batch * v71::kNumActionsV71,
                opt.v71_prec,
                /*prefer_bf16_vbank_inference_in=*/(opt.v71_prec == v71::PrecisionMode::Bf16Sr)
            );
        }
    } else {
        session.reset(h3_mjai_session_new());
        params = load_checkpoint_v2_new(opt.ckpt_path, nullptr, nullptr);
        ws = std::make_unique<PolicyForwardWorkspace>(
            params->config(),
            opt.max_batch,
            opt.max_batch * kMaxActions,
            opt.use_fp32
        );
        runner = std::make_unique<PolicyRunner>(32U * 1024U * 1024U, false, opt.use_fp8);
        if (opt.use_fp32) {
            params->sync_fp32_derived(nullptr);
        }
    }
    if (!session && !enc_pool) {
        throw std::runtime_error("h3_mjai_session_new returned null");
    }
    ArenaPlanner p;
    if (h100_fast) {
        const std::size_t ob = p.reserve<__nv_bfloat16>(mb_u * tok_elems, 256U);
        arena.allocate(p.total_bytes(256U));
        d_tb = arena.at<__nv_bfloat16>(ob);
    } else {
        const std::size_t ot = p.reserve<float>(h_t16.size(), 256U);
        const std::size_t od = p.reserve<std::int8_t>(h_ds.size(), 256U);
        const std::size_t oo = p.reserve<std::uint32_t>(h_of.size(), 64U);
        const std::size_t ol = p.reserve<std::uint8_t>(h_lg.size(), 64U);
        const std::size_t og = p.reserve<float>(h_lo.size(), 256U);
        const std::size_t ob1 = !h_b1.empty() ? p.reserve<float>(h_b1.size(), 64U) : 0U;
        const std::size_t ob2a = !h_b2a.empty() ? p.reserve<float>(h_b2a.size(), 64U) : 0U;
        const std::size_t ob2b = !h_b2b.empty() ? p.reserve<float>(h_b2b.size(), 64U) : 0U;
        arena.allocate(p.total_bytes(256U));
        d_tf = arena.at<float>(ot);
        d_tb = arena.at<__nv_bfloat16>(ot);
        d_ds = arena.at<std::int8_t>(od);
        d_of = arena.at<std::uint32_t>(oo);
        d_lg = arena.at<std::uint8_t>(ol);
        d_lo = arena.at<float>(og);
        if (!h_b1.empty()) {
            d_b1 = arena.at<float>(ob1);
            d_b2a = arena.at<float>(ob2a);
            d_b2b = arena.at<float>(ob2b);
        }
    }
}

void MjaiServer::apply_oorasu_rerank(
    std::span<const StateReq> stv,
    const std::uint32_t* of_base,
    const std::uint8_t* lg_base,
    float* lo_base
) {
    if (!oorasu_runner || !oorasu_runner->enabled()) {
        return;
    }
    const std::size_t n = stv.size();
    fill_oorasu_meta_batch(stv, lg_base, enc_pool.get(), session.get(), h_oorasu);
    (void)oorasu_runner->apply_host_logits(
        std::span<const v71::V71OorasuDecisionMeta>(h_oorasu.data(), n),
        std::span<const std::uint32_t>(of_base, n),
        std::span<const std::uint8_t>(lg_base, n),
        std::span<const std::uint8_t>(h_ai.data(), n * max_cand),
        /*is_action_kind=*/false,
        max_cand,
        lo_base,
        h100_fast ? serve_stream.get() : nullptr
    );
}

std::uint8_t MjaiServer::maybe_rung1_override(
    std::size_t i,
    std::uint32_t slot,
    std::uint8_t fallback_aid,
    const float* lo_base,
    const std::int8_t* ds_base,
    const std::uint32_t* of_base,
    const std::uint8_t* lg_base
) {
    return try_rung1_override_action(
        MjaiRung1OverrideArgs{
            rung1_searcher.get(),
            &rung1_tables.view,
            slot_session(slot),
            i,
            slot,
            fallback_aid,
            max_cand,
            d_b1 != nullptr,
            lo_base,
            ds_base,
            of_base,
            lg_base,
            h_ai.data(),
            h_b1.data(),
            h_b2a.data(),
            h_b2b.data(),
            opt.seed,
            &rung1_turn_seq,
        }
    );
}

void MjaiServer::react_chunk(std::span<const StateReq> stv, bool first_chunk, std::string& out) {
    const std::size_t n = stv.size();
    const bool need_f32 = (!h100_fast && (is_v71 || opt.use_fp32));
    std::uint16_t* const t16_base = h100_fast ? h_t16_pin->data() : h_t16.data();
    std::int8_t* const ds_base = h100_fast ? h_ds_pin->data() : h_ds.data();
    std::uint32_t* const of_base = h100_fast ? h_of_pin->data() : h_of.data();
    std::uint8_t* const lg_base = h100_fast ? h_lg_pin->data() : h_lg.data();
    float* const lo_base = h100_fast ? h_lo_pin->data() : h_lo.data();

    for (std::size_t i = 0U; i < n; ++i) {
        const StateReq& st = stv[i];
        if (st.slot == kUnsetSlot || st.player_id >= 4U) {
            throw std::runtime_error("react_batch state missing slot or player_id");
        }
        if (st.slot >= slots.size() || slots[st.slot] != st.player_id) {
            reset_slot(st.slot, st.player_id);
        }
    }

    const std::size_t rows = encode_mjai_chunk(
        MjaiEncodeChunkArgs{
            stv,
            enc_pool.get(),
            session.get(),
            t16_base,
            need_f32 ? h_t32.data() : nullptr,
            ds_base,
            h_ds_scratch.data(),
            of_base,
            lg_base,
            h_ai.data(),
            tok_elems,
            max_cand,
            need_f32,
        }
    );
    const int bi = static_cast<int>(n);
    const int ri = static_cast<int>(rows);
    if (h100_fast) {
        cudaStream_t s = serve_stream.get();
        mjai_h2d(d_tb, t16_base, n * tok_elems, s);
        mjai_h2d(v71_sh_ws->stage_desc_i8(), ds_base, rows * kActStride, s);
        mjai_h2d(v71_sh_ws->stage_offsets(), of_base, n, s);
        mjai_h2d(v71_sh_ws->stage_legal_count(), lg_base, n, s);
        v71::kernels::launch_v71_cast_bf16_to_f32(
            d_tb,
            v71_sh_ws->stage_tokens_f32(),
            n * tok_elems,
            s
        );
        v71::V71ForwardInputs fin{};
        fin.tokens_f32 = v71_sh_ws->stage_tokens_f32();
        fin.desc_i8 = v71_sh_ws->stage_desc_i8();
        fin.offsets = v71_sh_ws->stage_offsets();
        fin.legal_count = v71_sh_ws->stage_legal_count();
        fin.batch = bi;
        fin.total_cands = ri;
        fin.cand_cap = ri;
        fin.expect_backward = false;
        v71::V71ForwardOutputs fout{};
        fout.logits_out = v71_sh_ws->stage_logits_out();
        v71_gr_run->forward(*v71_runner, *v71_params, *v71_sh_ws, fin, fout, s);
        cuda_check(
            cudaMemcpyAsync(
                lo_base,
                v71_sh_ws->stage_logits_out(),
                rows * sizeof(float),
                cudaMemcpyDeviceToHost,
                s
            ),
            "mjai H100 D2H"
        );
        cuda_check(cudaStreamSynchronize(s), "mjai H100 sync");
    } else {
        cudaStream_t s = nullptr;
        mjai_h2d(d_ds, ds_base, rows * kActStride, s);
        mjai_h2d(d_of, of_base, n, s);
        mjai_h2d(d_lg, lg_base, n, s);
        if (is_v71) {
            mjai_h2d(d_tf, h_t32.data(), n * tok_elems, s);
            v71::V71ForwardInputs fin{};
            fin.tokens_f32 = d_tf;
            fin.desc_i8 = d_ds;
            fin.offsets = d_of;
            fin.legal_count = d_lg;
            fin.batch = bi;
            fin.total_cands = ri;
            fin.cand_cap = ri;
            fin.expect_backward = false;
            fin.run_critic = false;
            v71::V71ForwardOutputs fout{};
            fout.logits_out = d_lo;
            fout.b1_logits_out = d_b1;
            fout.b2a_logits_out = d_b2a;
            fout.b2b_logits_out = d_b2b;
            v71_runner->forward(*v71_params, *v71_ws, fin, fout, s);
        } else if (opt.use_fp32) {
            mjai_h2d(d_tf, h_t32.data(), n * tok_elems, s);
            runner->forward_ragged_fp32(
                *params,
                *ws,
                d_tf,
                d_ds,
                d_of,
                d_lg,
                bi,
                ri,
                d_lo,
                nullptr,
                s
            );
        } else {
            mjai_h2d(d_tb, t16_base, n * tok_elems, s);
            runner->forward_ragged_bf16(
                *params,
                *ws,
                d_tb,
                d_ds,
                d_of,
                d_lg,
                bi,
                ri,
                d_lo,
                nullptr,
                s
            );
        }
        cuda_check(cudaMemcpy(lo_base, d_lo, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        if (d_b1 != nullptr) {
            cuda_check(
                cudaMemcpy(h_b1.data(), d_b1, n * 34U * 4U * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H b1"
            );
            cuda_check(
                cudaMemcpy(h_b2a.data(), d_b2a, n * 3U * sizeof(float), cudaMemcpyDeviceToHost),
                "D2H b2a"
            );
            cuda_check(
                cudaMemcpy(
                    h_b2b.data(),
                    d_b2b,
                    n * 3U * 34U * sizeof(float),
                    cudaMemcpyDeviceToHost
                ),
                "D2H b2b"
            );
        }
    }
    apply_oorasu_rerank(stv, of_base, lg_base, lo_base);
    std::array<char, 256U> buf{};
    for (std::size_t i = 0U; i < n; ++i) {
        const auto pick = pick_action(lo_base + of_base[i], lg_base[i], opt, rng);
        const std::uint8_t aid = maybe_rung1_override(
            i,
            stv[i].slot,
            h_ai[i * max_cand + pick],
            lo_base,
            ds_base,
            of_base,
            lg_base
        );
        std::size_t len = 0U;
        if (h3_mjai_session_format_action(
                slot_session(stv[i].slot),
                stv[i].slot,
                aid,
                buf.data(),
                256U,
                &len
            ) != 0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        out +=
            ((!first_chunk || i > 0U) ? "," : "") + json_escape(std::string_view(buf.data(), len));
    }
}

bool MjaiServer::handle_line(std::string_view line) {
    MjaiRequest req = parse_mjai_request_line(line);
    if (req.op == "quit") {
        return false;
    }
    if (req.op == "feed" || req.op == "ponder") {
        if (req.slot == kUnsetSlot) {
            throw std::runtime_error(req.op + " requires slot/index");
        }
        if (req.pid < 4U && (req.slot >= slots.size() || slots[req.slot] != req.pid)) {
            reset_slot(req.slot, req.pid);
        }
        if (!req.ev.empty() &&
            h3_mjai_session_feed(slot_session(req.slot), req.slot, req.ev.data(), req.ev.size()) !=
                0) {
            throw std::runtime_error(h3_bc_last_error());
        }
        int sweeps = 0;
        if (req.op == "ponder" && rung1_searcher) {
            H3MjaiPublicState pub{};
            if (h3_mjai_session_public_state(slot_session(req.slot), req.slot, &pub) == 0 &&
                pub.valid != 0U) {
                const mahcu::State mst = v71::mahcu_state_from_mjai_public(pub, rung1_tables.view);
                const std::uint64_t pseed = opt.seed ^
                    ((++rung1_turn_seq) * 0xBF58476D1CE4E5B9ULL) ^
                    (static_cast<std::uint64_t>(req.slot) << 32U);
                sweeps = rung1_searcher->ponder_step(req.slot, mst, req.mcmc_steps, pseed);
            }
        }
        write_mjai_line(R"({"ok":true,"sweeps":)" + std::to_string(sweeps) + "}");
        return true;
    }
    if (req.op == "react_batch") {
        std::string reply = R"({"reactions":[)";
        const auto mb = static_cast<std::size_t>(opt.max_batch);
        for (std::size_t off = 0U; off < req.states.size(); off += mb) {
            const auto span =
                std::span(req.states).subspan(off, std::min(mb, req.states.size() - off));
            react_chunk(span, off == 0U, reply);
        }
        write_mjai_line(reply + "]}");
        return true;
    }
    if (req.op == "set_player_ids") {
        slots.assign(req.pids.size(), kUnsetSeat);
        for (std::size_t i = 0U; i < req.pids.size(); ++i) {
            reset_slot(static_cast<std::uint32_t>(i), req.pids[i]);
        }
    } else if (req.op == "start_game" || req.op == "end_game") {
        if (req.slot == kUnsetSlot) {
            throw std::runtime_error(req.op + " requires slot/index");
        }
        if (req.pid == kUnsetSeat && static_cast<std::size_t>(req.slot) < slots.size()) {
            req.pid = slots[static_cast<std::size_t>(req.slot)];
        }
        if (req.pid < 4U) {
            reset_slot(req.slot, req.pid);
        }
    } else if (req.op != "end_kyoku") {
        throw std::runtime_error("unknown mjai-serve op: " + req.op);
    }
    write_mjai_line("{\"ok\":true}");
    return true;
}

#endif

}  // namespace

int cmd_mjai_serve(const std::vector<std::string>& args) {
#ifndef HYDRA3_HAS_BC_RUST
    (void)mjai_detail::parse_serve_options(args);
    throw std::runtime_error("hydra3 mjai-serve requires HYDRA3_HAS_BC_RUST");
#else
    MjaiServer srv(mjai_detail::parse_serve_options(args));
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            if (!srv.handle_line(line)) {
                return 0;
            }
        } catch (const std::exception& ex) {
            write_mjai_line("{\"error\":" + json_escape(ex.what()) + "}");
            return 1;
        }
    }
    return 0;
#endif
}

}  // namespace hydra3::cli
