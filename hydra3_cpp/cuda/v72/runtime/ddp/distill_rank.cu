#include "distill_internal.hpp"

namespace hydra3::v72::ddp {

void DistillRankCtx::init(
    int r,
    int d,
    const V72DistillConfig& cfg,
    const V72ModelConfig& mcfg,
    const mahcu::Tables& tbl
) {
    rank = r;
    dev = d;
    ck(cudaSetDevice(dev), "ddp dist setDev");
    ck(cudaStreamCreate(&stream), "ddp dist stream");
    const int B = cfg.games;
    const Sz b = static_cast<Sz>(B);
    cap_cands = static_cast<U32>(B) * 64U;
    const U64 rseed =
        mahcu::lane_seed(mahcu::mix_u64(cfg.seed ^ static_cast<U64>(0xDD1572A1ULL)), r + 1);
    base_seed = rseed;
    rng_tick = 0ULL;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    batch = std::make_unique<mahcu::CudaBatch>(tbl, ecfg, B, rseed, false);
    batch->reset_with_epoch_async(next_epoch_seed(), stream);

    const auto t_prec =
        cfg.teacher_fp32 ? hydra3::v71::PrecisionMode::Fp32 : hydra3::v71::PrecisionMode::Bf16Sr;
    if (cfg.teacher_ckpt == "__synthetic__") {
        hydra3::v71::V71ModelConfig tcfg{};
        teacher = std::make_unique<hydra3::v71::V71PolicyParams>(tcfg, t_prec);
        teacher->init_seeded(cfg.seed + 17ULL);
        if (t_prec == hydra3::v71::PrecisionMode::Bf16Sr) {
            teacher->sync_bf16_from_f32(false, 0ULL, 0U, stream);
        }
    } else {
        teacher = hydra3::v71::load_v71_checkpoint_new(cfg.teacher_ckpt, t_prec);
    }
    teacher_ws = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
        teacher->config(),
        B,
        static_cast<int>(cap_cands),
        t_prec,
        t_prec == hydra3::v71::PrecisionMode::Bf16Sr
    );
    teacher_runner = std::make_unique<hydra3::v71::V71PolicyRunner>();

    student.allocate_and_init(mcfg, cfg.seed + 101ULL, true);
    if (r == 0 && !cfg.resume_ckpt.empty()) {
        student.load_safetensors(cfg.resume_ckpt, false);
    }
    ws.allocate(mcfg, B, static_cast<int>(cap_cands));
    opt.allocate(student);

    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "ddp dist mal");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "ddp dist memset");
    };
    mal(tok71_bf16, b * 39U * 64U);
    mal(tok71_f32, b * 39U * 64U);
    mal(tok72_pub, b * static_cast<Sz>(kV72PublicWireFloats));
    if (mcfg.is_priv_qcritic) {
        mal(tok72_priv, b * static_cast<Sz>(kV72PrivWireFloats));
    }
    mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
    mal(desc_compact, static_cast<Sz>(cap_cands) * 16U);
    mal(offsets, b);
    mal(lc, b);
    mal(d_tc, 2U);
    mal(events_u32, b * static_cast<Sz>(mcfg.effective_max_events()));
    mal(ev_lens, b);
    mal(b1_counts, b * 148U);
    mal(b1_rows, b * 4U);
    mal(b1_cols, b * 37U);
    mal(b2_wait_u64, b * 3U);
    mal(b2_danger_u64, b * 3U);
    mal(b2_wait, b * 102U);
    mal(b2_danger, b * 102U);
    mal(t_logits, static_cast<Sz>(cap_cands));
    mal(t_v4c, b * 4U);
    mal(rank4_soft_tgt, b * 16U);
    mal(actions, b);
    mal(loss7, 7U);
    ck(cudaMallocHost(&h_tc_pin, 2U * sizeof(U32)), "ddp pin tc2");
    ck(cudaMallocHost(&h_loss_pin, 7U * sizeof(float)), "ddp pin loss");
}

DistillRankCtx::~DistillRankCtx() {
    (void)cudaSetDevice(dev);
    if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
    }
    ws.free_all();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(tok71_bf16);
    fr(tok71_f32);
    fr(tok72_pub);
    fr(tok72_priv);
    fr(desc_dense);
    fr(desc_compact);
    fr(offsets);
    fr(lc);
    fr(d_tc);
    fr(events_u32);
    fr(ev_lens);
    fr(b1_counts);
    fr(b1_rows);
    fr(b1_cols);
    fr(b2_wait_u64);
    fr(b2_danger_u64);
    fr(b2_wait);
    fr(b2_danger);
    fr(t_logits);
    fr(t_v4c);
    fr(rank4_soft_tgt);
    fr(actions);
    fr(loss7);
    if (h_tc_pin != nullptr) {
        (void)cudaFreeHost(h_tc_pin);
    }
    if (h_loss_pin != nullptr) {
        (void)cudaFreeHost(h_loss_pin);
    }
    if (stream != nullptr) {
        (void)cudaStreamDestroy(stream);
    }
}

}  // namespace hydra3::v72::ddp
