#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank(int gen, int r) {
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(
        cfg.privq_factorization_a
    );
    auto& rk = *ranks[static_cast<Sz>(r)];
    rollout_rank_pre_and_steps(gen, r, rk);
    rollout_rank_privq_sweep(rk);
    rollout_rank_tv_and_dr(r, rk);
    rollout_rank_forks(r, rk);
    rollout_rank_bootstrap(rk);
}

}  // namespace hydra3::v72::ddp
