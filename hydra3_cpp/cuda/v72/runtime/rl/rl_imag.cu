#include "rl_internal.cuh"

namespace hydra3::v72::rl {

int compute_imag_cap(int games, int horizon) {
    const std::int64_t dec = static_cast<std::int64_t>(games) * static_cast<std::int64_t>(horizon);
    const int raw = static_cast<int>(dec / 16LL);
    const int aligned = (raw + 31) & ~31;
    const int dec_cap = static_cast<int>((dec / 64LL + 31LL) & ~31LL);
    const int upper = std::max(4096, std::max(games * 4, dec_cap));
    return std::max(64, std::min(upper, aligned));
}

int pick_imag_pad_batch(int chunk, int chunk_max, int avail_rows) noexcept {
    const int lim = std::min(chunk_max, avail_rows);
    if (chunk >= lim) {
        return chunk;
    }
    int pad_b = chunk;
    if (chunk <= 256) {
        pad_b = 256;
    } else if (chunk <= 512) {
        pad_b = 512;
    } else if (chunk <= 1024) {
        pad_b = 1024;
    } else {
        pad_b = 2048;
    }
    if (pad_b > lim) {
        return (lim >= 256) ? lim : chunk;
    }
    return std::max(chunk, pad_b);
}

int run_imag_deal_cv_pass(const ImagDealEvalCtx& ctx, cudaStream_t stream) {
    if (ctx.imag_m <= 0 || ctx.imag_batch == nullptr || ctx.rb == nullptr ||
        ctx.rb->imag_cap <= 0) {
        return 0;
    }
    auto& rb = *ctx.rb;
    if (ctx.kd_cnt_ready_ev != nullptr) {
        ck(cudaEventSynchronize(ctx.kd_cnt_ready_ev), "gh200 imag sync kd_cnt");
    } else {
        ck(cudaMemcpyAsync(
               rb.h_kd_cnt_pinned,
               rb.kd_cnt,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "imag d2h kd_cnt");
        ck(cudaStreamSynchronize(stream), "imag sync kd_cnt");
    }
    const int n_kd = std::min<int>(static_cast<int>(*rb.h_kd_cnt_pinned), rb.imag_cap);
    if (n_kd <= 0) {
        return 0;
    }
    ck(cudaMemsetAsync(rb.imag_v_sum, 0, static_cast<Sz>(n_kd) * 4U * sizeof(float), stream),
       "imag zero v_sum");

    mahcu::PacketV72DenseViews ipv{};
    ipv.tok_v71_bf16 = rb.imag_tok71;
    ipv.desc_i8 = rb.imag_desc_dense;
    ipv.tok_v72_pub_bf16 = rb.imag_tok_pub;
    ipv.tok_v72_priv_bf16 = rb.imag_tok_priv;
    const bool q_v73 = ctx.privq_ema->cfg.is_v73_wire();
    if (q_v73) {
        ipv.tok_ext_bf16 = rb.imag_tok_ext;
    }
    ipv.max_events = ctx.privq_ema->cfg.effective_max_events();
    ipv.enable_s3_equiv = ctx.privq_ema->cfg.enable_s3_equiv;
    const int chunk_max = std::max(1, std::min(ctx.ws_privq->max_batch, 2048));

    auto eval_pass = [&](bool is_real) {
        ctx.imag_batch->encode_packet_v72_dense_async(ipv, stream, n_kd);
        if (ctx.multi_lambda) {
            launch_v72_imag_deal_stamp_lambda(
                {rb.imag_tok_priv, rb.kd_g, rb.lane_lid, rb.lane_lambda, n_kd},
                stream
            );
        }
        for (int off = 0; off < n_kd; off += chunk_max) {
            const int chunk = std::min(chunk_max, n_kd - off);
            // Bucket variable final remainder into fixed power-of-2 sizes {256, 512, 1024, 2048}
            // so GH200 backbone CUDA Graphs never recapture per generation (zero math change:
            // padded tail is zero-filled for initcheck and accum_val reads only [0 .. chunk - 1]).
            const int pad_b = pick_imag_pad_batch(chunk, chunk_max, rb.imag_cap - off);
            if (pad_b > chunk) {
                const Sz pad_rows = static_cast<Sz>(pad_b - chunk);
                const Sz tail_off = static_cast<Sz>(off + chunk);
                ck(cudaMemsetAsync(
                       rb.imag_tok_priv + tail_off * static_cast<Sz>(kV72PrivWireFloats),
                       0,
                       pad_rows * static_cast<Sz>(kV72PrivWireFloats) * sizeof(std::uint16_t),
                       stream
                   ),
                   "imag zero pad tok_priv");
                if (q_v73 && rb.imag_tok_ext != nullptr) {
                    ck(cudaMemsetAsync(
                           rb.imag_tok_ext +
                               tail_off * static_cast<Sz>(kV72SeqLen * kV73TokExtCols),
                           0,
                           pad_rows * static_cast<Sz>(kV72SeqLen * kV73TokExtCols) *
                               sizeof(std::uint16_t),
                           stream
                       ),
                       "imag zero pad tok_ext");
                }
            }
            V72ForwardInput fin{};
            fin.batch = pad_b;
            fin.total_cands = 0;
            fin.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.imag_tok_priv + static_cast<Sz>(off) * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (q_v73 && rb.imag_tok_ext != nullptr) {
                fin.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.imag_tok_ext +
                    static_cast<Sz>(off) * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
            }
            fin.events_u32 = nullptr;
            fin.event_lens = nullptr;
            fin.event_seq_len = 0;
            fin.event_stride = 0;
            fin.skip_value_head = false;
            fin.skip_belief_heads = true;
            fin.q_payoff = ctx.payoff_vec;
            V72ForwardOutput fout{};
            v72_model_forward(*ctx.privq_ema, *ctx.ws_privq, fin, fout, false, stream);
            launch_v72_imag_deal_accum_val(
                {fout.rank4_logits,
                 rb.kd_dealer,
                 rb.kd_g,
                 ctx.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.imag_v_real,
                 rb.imag_v_sum,
                 off,
                 chunk,
                 ctx.uma_lambda,
                 ctx.utility_mode,
                 is_real},
                stream
            );
        }
    };

    eval_pass(true);
    for (int m = 1; m <= ctx.imag_m; ++m) {
        mahcu::imag_deal_reshuffle_async(
            *ctx.imag_batch,
            {n_kd,
             ctx.rng_seed,
             ctx.rng_step,
             static_cast<U32>(m),
             ctx.ecfg->rules.enable_ura_dora,
             ctx.ecfg->rules.enable_special_abortive_draw,
             ctx.imag_deal_anti},
            stream
        );
        eval_pass(false);
    }
    launch_v72_imag_deal_scatter_cv(
        {rb.kd_t,
         rb.kd_g,
         rb.imag_v_real,
         rb.imag_v_sum,
         rb.chance_cv4,
         n_kd,
         ctx.games,
         ctx.imag_m,
         ctx.eff_gamma,
         rb.aivat_delta_ch,
         rb.aivat_w_lag},
        stream
    );
    return n_kd;
}

}  // namespace hydra3::v72::rl
