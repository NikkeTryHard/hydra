#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

bool wait_for_ddp_mid_eval_handshake(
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
    ck(cudaStreamSynchronize(stream), "sync ddp mid-eval");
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
        EvalEmaSaveGuardDdp ema_guard(actor, eval_ema_f32);
        actor.save_safetensors(eval_ckpt, true, &actor_eval_ema_meta);
    }
    const std::string privq_ckpt = out_dir + "/privq.ema." + tag + ".safetensors";
    privq.save_safetensors(privq_ckpt, true, &privq_ema_meta);
    if (g_v72_ddp_preempt_requested != 0) {
        t_start += std::chrono::steady_clock::now() - pause_t0;
        std::printf(
            "[ppo-v72-ddp mid-eval] SIGUSR1 received before eval request at gen %d; aborting wait "
            "for preemption flush.\n",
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
    std::printf("[ppo-v72-ddp mid-eval] paused at gen %d waiting for %s\n", gen, done_path.c_str());
    std::fflush(stdout);
    while (!std::filesystem::exists(done_path)) {
        if (g_v72_ddp_preempt_requested != 0) {
            const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
            t_start += pause_dur;
            const double pause_sec = std::chrono::duration<double>(pause_dur).count();
            std::printf(
                "[ppo-v72-ddp mid-eval] SIGUSR1 received while waiting for %s after %.1fs; "
                "aborting wait for preemption flush.\n",
                done_path.c_str(),
                pause_sec
            );
            std::fflush(stdout);
            return false;
        }
        if (std::filesystem::exists(fail_path)) {
            throw std::runtime_error("ppo-v72-ddp mid-eval failed at " + tag);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto pause_dur = std::chrono::steady_clock::now() - pause_t0;
    t_start += pause_dur;
    const double pause_sec = std::chrono::duration<double>(pause_dur).count();
    std::printf("[ppo-v72-ddp mid-eval] resumed gen %d after %.1fs\n", gen, pause_sec);
    std::fflush(stdout);
    return (g_v72_ddp_preempt_requested == 0);
}

}  // namespace hydra3::v72::ddp
