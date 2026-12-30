#include "v72_bc_prefetch.cuh"
#include "v72_bc_trainer_context.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

H3BcV72StreamOpts BcEpochStream::make_opts(
    const V72BcConfig& cfg,
    int ep,
    Sz eff_chunk_dec,
    Sz eff_reservoir
) {
    H3BcV72StreamOpts sopts{};
    sopts.use_val = 0;
    sopts.chunk_decisions = eff_chunk_dec;
    sopts.num_workers = (cfg.num_workers > 0) ? static_cast<Sz>(cfg.num_workers) : 0U;
    sopts.start_game = 0U;
    sopts.start_decision = 0U;
    sopts.has_shuffle_seed = 1;
    sopts.shuffle_seed = mix_u64_bc(cfg.seed ^ static_cast<U64>(ep + 1));
    sopts.reservoir_decisions = eff_reservoir;
    sopts.player_weights_path_or_null =
        cfg.player_weights_path.empty() ? nullptr : cfg.player_weights_path.c_str();
    sopts.actor_weight_min = cfg.actor_weight_min;
    sopts.actor_weight_max = cfg.actor_weight_max;
    sopts.critic_subsample_kyoku = cfg.critic_subsample_kyoku ? 1 : 0;
    return sopts;
}

BcEpochStream::BcEpochStream(
    const H3BcManifest* manifest,
    const V72BcConfig& cfg,
    int ep,
    Sz global_mb,
    Sz eff_chunk_dec,
    Sz eff_reservoir
)
    : sopts(make_opts(cfg, ep, eff_chunk_dec, eff_reservoir)),
      prefetcher(manifest, sopts),
      cursor(prefetcher),
      async_pf(cursor, global_mb) {}

bool BcEpochStream::prime_next_batch(BcTrainerContext& ctx, int target_slot) {
    if (epoch_eof) {
        has_primed = false;
        primed_got = 0U;
        return false;
    }
    const Sz got = async_pf.pop(ctx.mb_raw);
    if (got == 0U) {
        epoch_eof = true;
        has_primed = false;
        primed_got = 0U;
        return false;
    }
    stage_global_to_slots(
        ctx.ranks,
        target_slot,
        ctx.mb_raw.data(),
        got,
        ctx.dummy_state,
        ctx.tables_owner.view,
        *ctx.host_pool,
        ctx.primed_r_cnt
    );
    run_ranks(ctx.devs, ctx.cfg.test_same_gpu, [&](int r) {
        auto& rk = *ctx.ranks[static_cast<Sz>(r)];
        encode_slot_async(
            rk,
            rk.slots[target_slot],
            ctx.primed_r_cnt[static_cast<Sz>(r)],
            ctx.acfg,
            ctx.qcfg,
            ctx.payoff,
            false,
            rk.enc_stream
        );
    });
    has_primed = true;
    primed_slot = target_slot;
    primed_got = got;
    return true;
}

#endif

}  // namespace hydra3::v72
