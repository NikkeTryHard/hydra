#include "v72_eval_models.cuh"

namespace hydra3::v72 {

void EvalSlotModel::init(
    const std::string& type,
    const std::string& arch,
    const std::string& ckpt,
    bool fp32,
    const std::string& prec_str,
    int B,
    int compact_b_cap,
    int cap_cands,
    bool hopper,
    U64 seed
) {
    family = type;
    is_hopper = hopper;
    if (fp32 && prec_str != "auto" && prec_str != "fp32") {
        throw std::invalid_argument(
            "run_v72_paired_eval: conflicting fp32 flag with precision: " + prec_str
        );
    }
    const std::string eff_prec = (fp32 && prec_str == "auto") ? std::string("fp32") : prec_str;
    if (type == "v72") {
        if (eff_prec != "auto" && eff_prec != "bf16") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v72 precision (only bf16/auto supported): " +
                eff_prec
            );
        }
        v72_cfg = v72_actor_config_from_name(arch);
        if (!ckpt.empty() && ckpt != "__synthetic__") {
            apply_v72_safetensors_meta(ckpt, v72_cfg);
        }
        v72 = std::make_unique<V72ModelParams>();
        v72->allocate_and_init(v72_cfg, seed, false);
        if (!ckpt.empty() && ckpt != "__synthetic__") {
            v72->load_safetensors(ckpt, false);
        }
        ws_v72 = std::make_unique<V72ModelWorkspace>();
        ws_v72->allocate(v72_cfg, std::max(B, compact_b_cap), cap_cands, true);
    } else if (type == "v71") {
        hydra3::v71::PrecisionMode prec = hydra3::v71::PrecisionMode::Bf16Sr;
        if (eff_prec == "fp32") {
            prec = hydra3::v71::PrecisionMode::Fp32;
        } else if (eff_prec == "tf32") {
            prec = hydra3::v71::PrecisionMode::Tf32;
        } else if (eff_prec == "bf16" || eff_prec == "auto") {
            prec = hydra3::v71::PrecisionMode::Bf16Sr;
        } else {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v71 precision: " + prec_str
            );
        }
        if (ckpt.empty() || ckpt == "__synthetic__") {
            hydra3::v71::V71ModelConfig v71c{};
            v71 = std::make_unique<hydra3::v71::V71PolicyParams>(v71c, prec);
            v71->init_seeded(seed);
            if (prec == hydra3::v71::PrecisionMode::Bf16Sr) {
                v71->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
            }
        } else {
            v71 = hydra3::v71::load_v71_checkpoint_new(ckpt, prec);
        }
        ws_v71 = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
            v71->config(),
            B,
            cap_cands,
            prec,
            prec == hydra3::v71::PrecisionMode::Bf16Sr
        );
        run_v71 = std::make_unique<hydra3::v71::V71PolicyRunner>();
    } else if (type == "mortal0308") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: mortal0308 requires exported safetensors path"
            );
        }
        hydra3::ext::MortalV4Config mcfg{};
        mcfg.weights_safetensors = ckpt;
        if (eff_prec == "fp32") {
            mcfg.precision = hydra3::ext::MortalPrecision::Fp32;
        } else if (eff_prec == "tf32") {
            mcfg.precision = hydra3::ext::MortalPrecision::Tf32;
        } else if (eff_prec == "bf16" || eff_prec == "auto") {
            mcfg.precision = hydra3::ext::MortalPrecision::Bf16;
        } else {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported mortal0308 precision: " + prec_str
            );
        }
        mortal = std::make_unique<hydra3::ext::MortalV4GpuEngine>(mcfg, B);
    } else if (type == "epsilon760") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: epsilon760 requires DJL weights.bin path"
            );
        }
        hydra3::ext::EpsilonPrismConfig ecfg{};
        ecfg.weights_bin = ckpt;
        if (eff_prec == "bf16") {
            ecfg.precision = hydra3::ext::EpsilonPrecision::Bf16;
        } else if (eff_prec == "fp32") {
            ecfg.precision = hydra3::ext::EpsilonPrecision::Fp32;
        } else if (eff_prec == "tf32" || eff_prec == "auto") {
            // Default "auto" to TF32: 997/1000 (99.70%) exact FP32 parity at ~3.7x faster GEMM!
            ecfg.precision = hydra3::ext::EpsilonPrecision::Tf32;
        } else {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported epsilon760 precision: " + prec_str
            );
        }
        epsilon = std::make_unique<hydra3::ext::EpsilonPrismGpuEngine>(ecfg, B);
    } else {
        throw std::invalid_argument("run_v72_paired_eval: unsupported model type: " + type);
    }
}

void EvalSlotModel::infer_actions(
    const mahcu::CudaBatch& batch,
    const EvalBuffers& buf,
    const EvalInferSide& s,
    cudaStream_t stream
) {
    if (s.active_n <= 0) {
        return;
    }
    if (family == "mortal0308") {
        mortal->infer_active_lanes_async(batch, s.active_lanes, s.active_n, s.out_actions, stream);
        return;
    }
    if (family == "epsilon760") {
        epsilon->infer_active_lanes_async(batch, s.active_lanes, s.active_n, s.out_actions, stream);
        return;
    }
    if (s.tc <= 0) {
        return;
    }
    const bool is_v72 = (family == "v72");
    const bool is_v73 = is_v72 && v72_cfg.is_v73_wire();
    const bool use_ev = is_v72 && v72_cfg.enable_event_gru;
    const int model_max_ev = is_v72 ? v72_cfg.effective_max_events() : kV72MaxEvents;
    // Rank 5 (Hopper-isolated): canonical batch/evlen/tc buckets kill 452-nvjet explosion,
    // hit lt_cache_gh200.bin WGMMA plans, avoid Event-GRU cudaMallocAsync (b*ev >= 256), and
    // unlock cached CUDA Graphs for hot recurring bucket triples!
    const int b_pad = (is_v72 && is_hopper)
        ? std::min(ws_v72->max_batch, bucket_hydra_batch_hopper(s.active_n))
        : s.active_n;
    const int ev_clamped = std::min(s.active_evlen, model_max_ev);
    const int evlen_pad =
        use_ev ? (is_hopper ? bucket_hydra_evlen_hopper(ev_clamped, model_max_ev) : ev_clamped) : 0;
    const int tc_pad =
        (is_v72 && is_hopper) ? bucket_hydra_tc_hopper(s.tc, ws_v72->max_cands) : s.tc;

    const bool use_slot_rng = (s.inv_t > 0.0F) && (buf.lane_rng_keys != nullptr) &&
        (buf.slot_rng_keys_compact != nullptr) && (buf.slot_rng_steps_compact != nullptr) &&
        (s.fast_hot != nullptr);
    v72_eval_gather_hydra_tok_kernel<<<static_cast<unsigned int>(b_pad), 256U, 0U, stream>>>(
        {s.active_lanes,
         s.active_n,
         b_pad,
         is_v72 ? nullptr : buf.tok71_bf16,
         is_v72 ? nullptr : buf.tok71_f32,
         is_v72 ? buf.tok72_pub_bf16 : nullptr,
         is_v72 ? buf.tok72_compact_bf16 : nullptr,
         is_v73 ? buf.tok_ext_bf16 : nullptr,
         is_v73 ? buf.tok_ext_compact_bf16 : nullptr,
         use_ev ? buf.events_u32 : nullptr,
         use_ev ? buf.events_compact_u32 : nullptr,
         use_ev ? buf.event_lens : nullptr,
         use_ev ? buf.event_lens_compact : nullptr,
         use_slot_rng ? buf.lane_rng_keys : nullptr,
         use_slot_rng ? s.fast_hot : nullptr,
         use_slot_rng ? buf.slot_rng_keys_compact : nullptr,
         use_slot_rng ? buf.slot_rng_steps_compact : nullptr,
         buf.max_events}
    );
    if (is_v72 && v72_cfg.enable_s3_equiv && buf.tok72_compact_bf16 != nullptr) {
        mahcu::cuda_detail::launch_packet_v73_sanitize_s3(
            s.active_n,
            buf.tok72_compact_bf16,
            stream
        );
    }

    const float* logits = s.v71_logits_buf;
    float* logits_mut = s.v71_logits_buf;
    if (is_v72) {
        V72ForwardInput fin{};
        fin.batch = b_pad;
        fin.total_cands = tc_pad;
        fin.tokens_bf16 = reinterpret_cast<const Bf16*>(buf.tok72_compact_bf16);
        fin.tok_ext_bf16 =
            is_v73 ? reinterpret_cast<const Bf16*>(buf.tok_ext_compact_bf16) : nullptr;
        fin.cand_feat_bf16 = is_v73 ? reinterpret_cast<const Bf16*>(s.cand_feat_compact) : nullptr;
        fin.desc_i8 = s.desc_compact;
        fin.offsets = s.offsets;
        fin.legal_count = s.lc;
        fin.events_u32 = use_ev ? buf.events_compact_u32 : nullptr;
        fin.event_lens = use_ev ? buf.event_lens_compact : nullptr;
        fin.event_seq_len = evlen_pad;
        fin.event_stride = use_ev ? buf.max_events : 0;
        fin.skip_value_head = true;
        fin.skip_belief_heads = true;
        V72ForwardOutput fout{};
        bool launched_graph = false;
        if (is_hopper && stream != nullptr) {
            const HydraEvalGraphKey gkey{
                s.desc_compact,
                is_v73 ? s.cand_feat_compact : nullptr,
                s.offsets,
                s.lc,
                b_pad,
                evlen_pad,
                tc_pad
            };
            auto it = v72_graphs.find(gkey);
            if (it == v72_graphs.end() && v72_graphs.size() < 64U) {
                it = v72_graphs.emplace(gkey, HydraEvalGraphEntry{}).first;
            }
            if (it != v72_graphs.end()) {
                auto& ent = it->second;
                ++ent.seen;
                if (ent.exec != nullptr) {
                    ck(cudaGraphLaunch(ent.exec, stream), "eval v72 graph launch");
                    logits = ws_v72->logits_out;
                    launched_graph = true;
                } else if (!ent.failed && ent.seen == 16) {
                    // All cuBLASLt plans (calls>=12) & EVT/Event-GRU attrs are already warm!
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess) {
                        bool cap_ok = true;
                        try {
                            v72_model_forward(*v72, *ws_v72, fin, fout, false, stream);
                        } catch (...) {
                            cap_ok = false;
                        }
                        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                        if (cap_ok && end_err == cudaSuccess && graph != nullptr) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, graph, 0ULL) == cudaSuccess) {
                                ent.exec = exec;
                                ck(cudaGraphLaunch(ent.exec, stream), "eval v72 graph launch");
                                logits = ws_v72->logits_out;
                                launched_graph = true;
                            } else {
                                (void)cudaGetLastError();
                                ent.failed = true;
                            }
                        } else {
                            (void)cudaGetLastError();
                            ent.failed = true;
                        }
                        if (graph != nullptr) {
                            (void)cudaGraphDestroy(graph);
                        }
                    } else {
                        (void)cudaGetLastError();
                        ent.failed = true;
                    }
                }
            }
        }
        if (!launched_graph) {
            v72_model_forward(*v72, *ws_v72, fin, fout, false, stream);
            logits = fout.action_logits;
        }
        logits_mut = ws_v72->logits_out;
    } else {
        hydra3::v71::V71ForwardInputs tin{};
        tin.tokens_f32 = buf.tok71_f32;
        tin.desc_i8 = s.desc_compact;
        tin.offsets = s.offsets;
        tin.legal_count = s.lc;
        tin.batch = s.active_n;
        tin.total_cands = s.tc;
        tin.cand_cap = s.tc;
        tin.run_value_hl = false;
        tin.run_belief_b12 = false;
        tin.run_belief_b3 = false;
        tin.expect_backward = false;
        tin.run_critic = false;
        hydra3::v71::V71ForwardOutputs tout{};
        tout.logits_out = s.v71_logits_buf;
        run_v71->forward(*v71, *ws_v71, tin, tout, stream);
    }
    // Strictly AFTER v72_model_forward / cudaGraphLaunch (OUTSIDE CUDA Graph capture!)
    // and BEFORE logsoftmax_sample: optional Hero-only 0-ply RC-7 AgariOrder.CERTIFIED clamp.
    if (s.apply_agari_cert_0ply && is_v72 && buf.tok72_compact_bf16 != nullptr &&
        logits_mut != nullptr) {
        eval_detail::launch_v72_eval_apply_agari_cert_0ply(
            buf.tok72_compact_bf16,
            s.desc_compact,
            s.offsets,
            s.lc,
            logits_mut,
            s.active_n,
            stream
        );
    }
    RlSampleV72Views sv{};
    sv.logits = logits;
    sv.desc_i8 = s.desc_compact;
    sv.offsets = s.offsets;
    sv.legal_count = s.lc;
    sv.action_id_out = buf.act_compact;
    if (use_slot_rng) {
        sv.slot_rng_keys_opt = buf.slot_rng_keys_compact;
        sv.slot_rng_steps_opt = buf.slot_rng_steps_compact;
    }
    launch_v72_logsoftmax_sample(
        {s.active_n, s.inv_t, s.rng_step, s.rng_seed, s.rng_stream_id},
        sv,
        stream
    );
    const unsigned int s_blks = static_cast<unsigned int>((s.active_n + 255) / 256);
    v72_eval_scatter_actions_kernel<<<s_blks, 256U, 0U, stream>>>(
        s.active_lanes,
        buf.act_compact,
        s.out_actions,
        s.out_actions_mirror,
        s.active_n
    );
}

}  // namespace hydra3::v72
