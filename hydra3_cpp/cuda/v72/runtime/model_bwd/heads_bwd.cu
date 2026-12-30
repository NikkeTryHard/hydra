#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_belief_b1(V72BwdContext& ctx);
void v72_bwd_belief_b2(V72BwdContext& ctx);

void v72_bwd_belief(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    const auto& in = ctx.in;
    if (!cfg.is_priv_qcritic && !in.skip_belief_heads) {
        v72_bwd_belief_b1(ctx);
        v72_bwd_belief_b2(ctx);
    }
}

void v72_bwd_heads(V72BwdContext& ctx) {
    v72_bwd_action_heads(ctx);
    v72_bwd_critic(ctx);
    v72_bwd_belief(ctx);
}

}  // namespace hydra3::v72
