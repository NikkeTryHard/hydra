#include "rl_internal.cuh"

namespace hydra3::v72::rl {

bool wait_for_mid_eval_handshake(
    const std::string& out_dir,
    int gen,
    V72ModelParams& actor,
    V72ModelParams& privq,
    float* eval_ema_f32,
    const std::map<std::string, std::string>& actor_ema_meta,
    const std::map<std::string, std::string>& actor_eval_ema_meta,
    const std::map<std::string, std::string>& privq_ema_meta,
    cudaStream_t stream,
    std::chrono::steady_clock::time_point& t_start
) {
    const auto pause_t0 = std::chrono::steady_clock::now();
    ck(cudaStreamSynchronize(stream), "sync rl mid-eval");
    const std::filesystem::path eval_dir = std::filesystem::path(out_dir) / "evals";
    std::filesystem::create_directories(eval_dir);
    char tag_buf[32];
    std::snprintf(tag_buf, sizeof(tag_buf), "gen%04d", gen);
    const std::string tag(tag_buf);
    const std::string ckpt = out_dir + "/actor.ema." + tag + ".safetensors";
    actor.save_safetensors(ckpt, true, &actor_ema_meta);
    std::string eval_ckpt = ckpt;
    if (eval_ema_f32 != nullptr) {
        eval_ckpt = out_dir + "/actor.eval_ema." + tag + ".safetensors";
        EvalEmaSaveGuard ema_guard(actor, eval_ema_f32);
        actor.save_safetensors(eval_ckpt, true, &actor_eval_ema_meta);
    }
    const std::string privq_ckpt = out_dir + "/privq.ema." + tag + ".safetensors";
    privq.save_safetensors(privq_ckpt, true, &privq_ema_meta);
    if (g_v72_preempt_requested != 0) {
        t_start += std::chrono::steady_clock::now() - pause_t0;
        std::printf(
            "[ppo-v72 mid-eval] SIGUSR1 received before eval request at gen %d; aborting wait for "
            "preemption flush.\n",
            gen
        );
        std::fflush(stdout);
        return false;
    }
    const std::filesystem::path done_path = eval_dir / (".eval_done_" + tag);
    const std::filesystem::path fail_path = eval_dir / (".eval_fail_" + tag);
    const std::filesystem::path req_tmp = eval_dir / (".eval_req_" + tag + ".tmp");
    const std::filesystem::path req_path = eval_dir / (".eval_req_" + tag);
    std::error_code ec;
    std::filesystem::remove(done_path, ec);
    std::filesystem::remove(fail_path, ec);
    {
        std::ofstream reqf(req_tmp, std::ios::trunc);
        reqf << gen << "\n" << eval_ckpt << "\n";
        reqf.flush();
    }
    std::filesystem::rename(req_tmp, req_path);
    std::printf("[ppo-v72 mid-eval] paused at gen %d waiting for %s\n", gen, done_path.c_str());
    std::fflush(stdout);
    while (!std::filesystem::exists(done_path)) {
        if (g_v72_preempt_requested != 0) {
            const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
            t_start += pause_dur;
            const double pause_sec = std::chrono::duration<double>(pause_dur).count();
            std::printf(
                "[ppo-v72 mid-eval] SIGUSR1 received while waiting for %s after %.1fs; aborting "
                "wait for preemption flush.\n",
                done_path.c_str(),
                pause_sec
            );
            std::fflush(stdout);
            return false;
        }
        if (std::filesystem::exists(fail_path)) {
            throw std::runtime_error("ppo-v72 mid-eval failed at " + tag);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
    t_start += pause_dur;
    const double pause_sec = std::chrono::duration<double>(pause_dur).count();
    std::printf("[ppo-v72 mid-eval] resumed gen %d after %.1fs\n", gen, pause_sec);
    std::fflush(stdout);
    return (g_v72_preempt_requested == 0);
}

V72ForwardInput make_league_slice_fwd_input(
    const V72ForwardInput& fin_a,
    int slice_start,
    int slice_len,
    int tc_opp,
    Sz ev_s,
    const std::int8_t* opp_desc_c,
    const std::uint16_t* opp_cand_feat_c,
    const U32* opp_offsets,
    bool actor_is_v73
) noexcept {
    V72ForwardInput fin_opp = fin_a;
    const Sz s0 = static_cast<Sz>(slice_start);
    fin_opp.batch = slice_len;
    fin_opp.total_cands = tc_opp;
    fin_opp.tokens_bf16 = fin_a.tokens_bf16 + s0 * static_cast<Sz>(kV72PublicWireFloats);
    if (fin_a.tok_ext_bf16 != nullptr) {
        fin_opp.tok_ext_bf16 =
            fin_a.tok_ext_bf16 + s0 * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    }
    if (fin_a.events_u32 != nullptr) {
        fin_opp.events_u32 = fin_a.events_u32 + s0 * ev_s;
    }
    if (fin_a.event_lens != nullptr) {
        fin_opp.event_lens = fin_a.event_lens + s0;
    }
    if (fin_a.cd1_row_sums_4 != nullptr) {
        fin_opp.cd1_row_sums_4 = fin_a.cd1_row_sums_4 + s0 * 4U;
    }
    if (fin_a.cd1_col_sums_37 != nullptr) {
        fin_opp.cd1_col_sums_37 = fin_a.cd1_col_sums_37 + s0 * 37U;
    }
    fin_opp.desc_i8 = opp_desc_c;
    fin_opp.cand_feat_bf16 = (actor_is_v73 && opp_cand_feat_c != nullptr)
        ? reinterpret_cast<const Bf16*>(opp_cand_feat_c)
        : nullptr;
    fin_opp.offsets = opp_offsets;
    fin_opp.legal_count = fin_a.legal_count + s0;
    fin_opp.skip_value_head = true;
    fin_opp.skip_belief_heads = true;
    fin_opp.skip_q_pub_head = true;
    return fin_opp;
}

void Gh200RlSyncState::init(int num_forks) {
    ck(cudaEventCreateWithFlags(&tc_ev, cudaEventDisableTiming), "gh200 tc_ev");
    ck(cudaEventCreateWithFlags(&fork_d2h_ev, cudaEventDisableTiming), "gh200 fork_ev");
    ck(cudaEventCreateWithFlags(&tv_ready_ev, cudaEventDisableTiming), "gh200 tv_ev");
    ck(cudaEventCreateWithFlags(&ep0_ev, cudaEventDisableTiming), "gh200 ep0_ev");
    ck(cudaEventCreateWithFlags(&kd_cnt_ev, cudaEventDisableTiming), "gh200 kd_cnt_ev");
    ck(cudaEventCreateWithFlags(&cstar_ev, cudaEventDisableTiming), "gh200 cstar_ev");
    ck(cudaMallocHost(&h_ep0_pin, 6U * sizeof(float)), "gh200 ep0_pin");
    ck(cudaMallocHost(&h_tv_pin, 4U * sizeof(U32)), "gh200 tv_pin");
    ck(cudaMallocHost(&h_tv_loss_pin, 7U * sizeof(float)), "gh200 tv_loss_pin");
    if (num_forks > 0) {
        ck(cudaMallocHost(&h_fork_u8_pin, static_cast<Sz>(num_forks) * 2U), "gh200 fork_u8");
        ck(cudaMallocHost(&h_fork_f32_pin, static_cast<Sz>(num_forks) * 6U * sizeof(float)),
           "gh200 fork_f32");
    }
}

Gh200RlSyncState::~Gh200RlSyncState() {
    auto de = [](cudaEvent_t& e) {
        if (e != nullptr) {
            (void)cudaEventDestroy(e);
            e = nullptr;
        }
    };
    auto fh = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFreeHost(p);
            p = nullptr;
        }
    };
    de(tc_ev);
    de(fork_d2h_ev);
    de(tv_ready_ev);
    de(ep0_ev);
    de(kd_cnt_ev);
    de(cstar_ev);
    fh(h_ep0_pin);
    fh(h_tv_pin);
    fh(h_tv_loss_pin);
    fh(h_fork_u8_pin);
    fh(h_fork_f32_pin);
}

void sync_eval_clone_from_ema(const V72ModelParams& src, V72ModelParams& dst, cudaStream_t stream) {
    ck(cudaMemcpyAsync(
           dst.master_f32,
           src.ema_f32,
           src.total_numel * sizeof(float),
           cudaMemcpyDeviceToDevice,
           stream
       ),
       "sync ema clone");
    dst.sync_bf16_from_f32(stream);
}

}  // namespace hydra3::v72::rl
