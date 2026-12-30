#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::run_base_search() {
    const int base_req_k =
        (cfg.screen_worlds > cfg.num_worlds) ? cfg.screen_worlds : cfg.num_worlds;
    const int req_k =
        cfg.enable_bayes_reweight ? std::max(base_req_k, 2 * cfg.num_worlds) : base_req_k;
    K = std::clamp(req_k, 1, max_worlds_);
    base_mode = (cfg.rung == V72Rung::Rung1B1 || bnet_opt == nullptr) ? V72SearchMode::Rung1B1
                                                                      : V72SearchMode::Rung2BNet;
    V72SearchConfig bc{base_mode, K, cfg.tau, cfg.beta, cfg.world_temp, cfg.rng_seed, payoff_vec};
    res.base = base_.search_decision(actor, privq_opt, bnet_opt, st_in, bc, stream);
    res.oorasu_active = is_oorasu;
    worlds_valid_reported = std::max(0, K - res.base.riichi_invalid_worlds);
}

void SearchR34Run::init_world_tracking() {
    K_eff = K;
    d_valid_perm = nullptr;
    valid_worlds.resize(static_cast<Sz>(K));
    std::iota(valid_worlds.begin(), valid_worlds.end(), 0);
    bayes_reweighted = false;
    q_kxa_downloaded = false;
}

void SearchR34Run::compact_invalid_worlds() {
    // Bug 2B: Always-on valid-world compaction whenever 0 < riichi_invalid_worlds < K
    // (skipped when Bayesian systematic resampling already built posterior `d_world_perm_`).
    if (!bayes_reweighted && res.base.riichi_invalid_worlds > 0 &&
        res.base.riichi_invalid_worlds < K && base_.last_world_valid_dev() != nullptr) {
        ck(cudaMemcpyAsync(
               h_world_valid_pin_,
               base_.last_world_valid_dev(),
               static_cast<Sz>(K) * sizeof(std::uint8_t),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "r34 wvalid d2h");
        ck(cudaStreamSynchronize(stream), "r34 wvalid sync");
        std::vector<int> compact_w;
        compact_w.reserve(static_cast<Sz>(K));
        for (int k = 0; k < K; ++k) {
            if (h_world_valid_pin_[k] != 0U) {
                compact_w.push_back(k);
            }
        }
        if (!compact_w.empty() && static_cast<int>(compact_w.size()) < K) {
            K_eff = static_cast<int>(compact_w.size());
            valid_worlds = std::move(compact_w);
            ck(cudaMemcpyAsync(
                   d_world_perm_,
                   valid_worlds.data(),
                   static_cast<Sz>(K_eff) * sizeof(int),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "r34 wperm h2d");
            d_valid_perm = d_world_perm_;
        }
    }
}

}  // namespace hydra3::v72
