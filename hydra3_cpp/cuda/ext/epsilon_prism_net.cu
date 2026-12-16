// Clean-room 100% GPU CUDA/cuBLAS Epsilon-Prism v760 (`epsilon-prism-v2`) Neural Backbone,
// DJL weights.bin loader, workspace/buffer lifecycle, and host forward driver.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {
namespace {

// Minimal Big-Endian DJL weights.bin Reader (verified against Epsilon v760)
struct DjlReader {
    std::vector<u8> data;
    Sz pos = 0U;

    explicit DjlReader(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("epsilon_prism: failed to open weights.bin: " + path);
        }
        const auto sz = f.tellg();
        if (sz <= 0) {
            throw std::runtime_error("epsilon_prism: empty weights.bin: " + path);
        }
        data.resize(static_cast<Sz>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(data.data()), sz)) {
            throw std::runtime_error("epsilon_prism: failed reading weights.bin: " + path);
        }
    }

    void need(Sz n) const {
        if (pos + n > data.size()) {
            throw std::runtime_error("epsilon_prism: unexpected EOF in weights.bin");
        }
    }

    u8 read_u8() {
        need(1U);
        return data[pos++];
    }

    u16 read_u16_be() {
        need(2U);
        const u16 v = static_cast<u16>((static_cast<u16>(data[pos]) << 8U) | data[pos + 1U]);
        pos += 2U;
        return v;
    }

    i32 read_i32_be() {
        need(4U);
        const u32 v = (static_cast<u32>(data[pos]) << 24U) |
            (static_cast<u32>(data[pos + 1U]) << 16U) | (static_cast<u32>(data[pos + 2U]) << 8U) |
            static_cast<u32>(data[pos + 3U]);
        pos += 4U;
        return static_cast<i32>(v);
    }

    std::int64_t read_i64_be() {
        const std::uint64_t hi = static_cast<u32>(read_i32_be());
        const std::uint64_t lo = static_cast<u32>(read_i32_be());
        return static_cast<std::int64_t>((hi << 32U) | lo);
    }

    std::string read_utf() {
        const u16 len = read_u16_be();
        need(len);
        std::string s(reinterpret_cast<const char*>(data.data() + pos), len);
        pos += len;
        return s;
    }

    void read_block_header() {
        const u8 ver = read_u8();
        const i32 n_shapes = read_i32_be();
        if (ver != 1U || n_shapes != 0) {
            throw std::runtime_error("epsilon_prism: unexpected DJL block header");
        }
    }

    std::vector<float> read_param(const char* expected_name, Sz expected_numel) {
        const u16 tag = read_u16_be();
        if (tag != 0x0050U) {
            throw std::runtime_error(
                std::string("epsilon_prism: expected present param for ") + expected_name
            );
        }
        (void)read_u8();  // paramVersion
        const std::string pname = read_utf();
        if (pname != expected_name) {
            throw std::runtime_error(
                std::string("epsilon_prism: param name mismatch: got ") + pname + " expected " +
                expected_name
            );
        }
        const std::string magic = read_utf();
        if (magic != "NDAR") {
            throw std::runtime_error("epsilon_prism: bad NDAR magic");
        }
        (void)read_i32_be();  // ndVersion
        const u8 has_name = read_u8();
        if (has_name != 0U) {
            (void)read_utf();
        }
        const std::string coding = read_utf();
        const std::string dtype = read_utf();
        if (coding != "DENSE" || dtype != "FLOAT32") {
            throw std::runtime_error(
                "epsilon_prism: unsupported coding/dtype: " + coding + "/" + dtype
            );
        }
        const i32 ndim = read_i32_be();
        Sz numel = 1U;
        for (int i = 0; i < ndim; ++i) {
            numel *= static_cast<Sz>(read_i64_be());
        }
        const i32 lay_len = read_i32_be();
        for (int i = 0; i < lay_len; ++i) {
            (void)read_u16_be();
        }
        const u8 endian = read_u8();
        const i32 nbytes = read_i32_be();
        if (endian != 0x3CU || numel != expected_numel ||
            static_cast<Sz>(nbytes) != expected_numel * sizeof(float)) {
            throw std::runtime_error(
                std::string("epsilon_prism: tensor shape/endian mismatch for ") + expected_name
            );
        }
        need(static_cast<Sz>(nbytes));
        std::vector<float> out(expected_numel);
        std::memcpy(out.data(), data.data() + pos, static_cast<Sz>(nbytes));
        pos += static_cast<Sz>(nbytes);
        return out;
    }
};

}  // namespace

struct EpsilonNetWeights {
    struct LinW {
        float* f32 = nullptr;
        Bf16* bf16 = nullptr;
        float* bias = nullptr;
    };

    struct EncW {
        float* attn_norm = nullptr;
        LinW qkv{};
        float* rel = nullptr;
        LinW out{};
        float* ffn_norm = nullptr;
        LinW up{};
        LinW down{};
    };

    float* tabG = nullptr;
    LinW projG{};
    float* tabP = nullptr;
    LinW projP{};
    float* tabT = nullptr;
    LinW projT{};
    float* tabE = nullptr;
    LinW projE{};

    EncW enc[2]{};
    float* final_gain = nullptr;

    float* cand_tab = nullptr;
    LinW cand_proj{};
    LinW cand_tile_entry{};
    float* cand_qnorm = nullptr;
    LinW cand_q{};
    LinW cand_kv{};
    float* cand_code_k = nullptr;
    float* cand_code_v = nullptr;
    LinW cand_out{};
    float* cand_ffn_norm = nullptr;
    LinW cand_up{};
    LinW cand_down{};

    float* dv_norm = nullptr;
    LinW dv_hid{};
    float* dv_out = nullptr;
    float* dv_exact = nullptr;

    float* g_norm = nullptr;
    LinW g_hid{};
    float* g_kind_off = nullptr;
    float* g_exact_proj = nullptr;
    float* g_out = nullptr;
    float* g_out_bias = nullptr;
    float* g_exact_out = nullptr;

    std::vector<void*> allocs;

    EpsilonNetWeights() = default;
    EpsilonNetWeights(const EpsilonNetWeights&) = delete;
    EpsilonNetWeights& operator=(const EpsilonNetWeights&) = delete;

    ~EpsilonNetWeights() {
        for (void* p : allocs) {
            if (p != nullptr)
                (void)cudaFree(p);
        }
    }

    void track_alloc(void* p) {
        try {
            allocs.push_back(p);
        } catch (...) {
            (void)cudaFree(p);
            throw;
        }
    }

    float* upload(const std::vector<float>& v) {
        float* d = nullptr;
        eps_ck(cudaMalloc(&d, v.size() * sizeof(float)), "eps malloc w");
        track_alloc(d);
        eps_ck(
            cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice),
            "eps h2d w"
        );
        return d;
    }

    Bf16* to_bf16(const float* src, Sz n) {
        Bf16* d = nullptr;
        eps_ck(cudaMalloc(&d, n * sizeof(Bf16)), "eps malloc bf16");
        track_alloc(d);
        launch_eps_cast_f32_bf16({src, d, n}, nullptr);
        return d;
    }

    void load(const std::string& path, bool need_bf16) {
        DjlReader r(path);
        auto up_mat = [&](const char* nm, Sz n, bool mk_bf16) -> LinW {
            LinW lw{};
            lw.f32 = upload(r.read_param(nm, n));
            if (mk_bf16)
                lw.bf16 = to_bf16(lw.f32, n);
            return lw;
        };
        auto up_vec = [&](const char* nm, Sz n) -> float* {
            return upload(r.read_param(nm, n));
        };

        // Root PrismNetwork
        r.read_block_header();
        // 1. stateEmbedding
        r.read_block_header();
        tabG = up_vec("tableG", 149U * 16U);
        projG = up_mat("projectG", 256U * kProjInG, need_bf16);
        projG.bias = up_vec("projectGBias", 256U);
        tabP = up_vec("tableP", 238U * 16U);
        projP = up_mat("projectP", 256U * kProjInP, need_bf16);
        projP.bias = up_vec("projectPBias", 256U);
        tabT = up_vec("tableT", 91U * 8U);
        projT = up_mat("projectT", 256U * kProjInT, need_bf16);
        projT.bias = up_vec("projectTBias", 256U);
        tabE = up_vec("tableE", 193U * 8U);
        projE = up_mat("projectE", 256U * kProjInE, need_bf16);
        projE.bias = up_vec("projectEBias", 256U);
        // 2 & 3. encoder0, encoder1
        for (int e = 0; e < 2; ++e) {
            r.read_block_header();
            enc[e].attn_norm = up_vec("attentionNorm", 256U);
            enc[e].qkv = up_mat("qkv", 384U * 256U, need_bf16);
            enc[e].qkv.bias = up_vec("qkvBias", 384U);
            enc[e].rel = up_vec("relation", 112U * 8U);
            enc[e].out = up_mat("output", 256U * 128U, need_bf16);
            enc[e].out.bias = up_vec("outputBias", 256U);
            enc[e].ffn_norm = up_vec("ffnNorm", 256U);
            enc[e].up = up_mat("up", 512U * 256U, need_bf16);
            enc[e].up.bias = up_vec("upBias", 512U);
            enc[e].down = up_mat("down", 256U * 512U, need_bf16);
            enc[e].down.bias = up_vec("downBias", 256U);
        }
        // 4. finalNorm
        r.read_block_header();
        final_gain = up_vec("gain", 256U);
        // 5. candidate
        r.read_block_header();
        cand_tab = up_vec("table", 255U * 8U);
        cand_proj = up_mat("project", 256U * kProjInC, need_bf16);
        cand_proj.bias = up_vec("projectBias", 256U);
        cand_tile_entry = up_mat("tileEntry", 256U * 256U, need_bf16);
        cand_qnorm = up_vec("queryNorm", 256U);
        cand_q = up_mat("query", 128U * 256U, need_bf16);
        cand_q.bias = up_vec("queryBias", 128U);
        cand_kv = up_mat("keyValue", 256U * 256U, need_bf16);
        cand_kv.bias = up_vec("keyValueBias", 256U);
        cand_code_k = up_vec("codeKey", kCandCodes * 128U);
        cand_code_v = up_vec("codeValue", kCandCodes * 128U);
        cand_out = up_mat("output", 256U * 128U, need_bf16);
        cand_out.bias = up_vec("outputBias", 256U);
        cand_ffn_norm = up_vec("ffnNorm", 256U);
        cand_up = up_mat("up", 512U * 256U, need_bf16);
        cand_up.bias = up_vec("upBias", 512U);
        cand_down = up_mat("down", 256U * 512U, need_bf16);
        cand_down.bias = up_vec("downBias", 256U);
        // 6. discardValue
        r.read_block_header();
        dv_norm = up_vec("norm", 256U);
        dv_hid = up_mat("hidden", 256U * 256U, need_bf16);
        dv_hid.bias = up_vec("hiddenBias", 256U);
        dv_out = up_vec("output", 256U);
        dv_exact = up_vec("exact", 8U);
        // 7. gates
        r.read_block_header();
        g_norm = up_vec("norm", 256U);
        g_hid = up_mat("hidden", 256U * 768U, need_bf16);
        g_hid.bias = up_vec("hiddenBias", 256U);
        g_kind_off = up_vec("kindOffset", kGateKinds * 256U);
        g_exact_proj = up_vec("exactProjection", kGateKinds * 256U * 10U);
        g_out = up_vec("output", kGateKinds * 256U);
        g_out_bias = up_vec("outputBias", kGateKinds);
        g_exact_out = up_vec("exactOutput", kGateKinds * 10U);
        if (need_bf16) {
            eps_ck(cudaDeviceSynchronize(), "eps weights bf16 sync");
        }
    }
};

struct EpsilonNetWorkspace {
    cublasHandle_t cublas = nullptr;
    int max_b = 0;
    int max_t = 0;
    int max_a = 0;
    EpsilonPrecision prec = EpsilonPrecision::Bf16;

    float* pack_f32 = nullptr;
    Bf16* pack_bf16 = nullptr;
    float* g_out = nullptr;
    float* p_out = nullptr;
    float* t_out = nullptr;
    float* e_out = nullptr;
    float* h0 = nullptr;  // [B, kMaxSeq, 256]
    float* h_norm = nullptr;  // [B, kMaxSeq, 256]
    Bf16* h_norm_bf16 = nullptr;
    float* qkv = nullptr;  // [B, kMaxSeq, 384]
    float* attn_f32 = nullptr;  // [B, kMaxSeq, 128]
    Bf16* attn_bf16 = nullptr;
    float* ffn_mid = nullptr;  // [B, kMaxSeq, 512]
    Bf16* ffn_mid_bf16 = nullptr;
    float* h_fixed = nullptr;  // [B, 39, 256]
    float* states = nullptr;  // [B, 39, 256]
    Bf16* states_bf16 = nullptr;

    float* cand_start = nullptr;  // [max_t, 256]
    float* cand_tile = nullptr;  // [max_t, 256]
    Bf16* cand_tile_bf16 = nullptr;
    float* cand_q = nullptr;  // [max_t, 128]
    float* cand_kv = nullptr;  // [B, 39, 256]
    float* cand_attn = nullptr;  // [max_t, 128]
    Bf16* cand_attn_bf16 = nullptr;
    float* cand_ffn = nullptr;  // [max_t, 512]
    Bf16* cand_ffn_bf16 = nullptr;
    float* cand_z = nullptr;  // [max_t, 256]
    float* B_val = nullptr;  // [max_t]

    float* g_in_f32 = nullptr;  // [max_a, 768]
    Bf16* g_in_bf16 = nullptr;
    float* g_hid = nullptr;  // [max_a, 256]
    float* delta_val = nullptr;  // [max_a]

    std::vector<void*> allocs;

    EpsilonNetWorkspace() = default;
    EpsilonNetWorkspace(const EpsilonNetWorkspace&) = delete;
    EpsilonNetWorkspace& operator=(const EpsilonNetWorkspace&) = delete;

    void track_alloc(void* p) {
        try {
            allocs.push_back(p);
        } catch (...) {
            (void)cudaFree(p);
            throw;
        }
    }

    void allocate(int max_batch, EpsilonPrecision p) {
        max_b = max_batch;
        max_t = max_batch * kMaxTransPerGame;
        max_a = max_batch * kMaxActPerGame;
        prec = p;
        eps_ck_bl(cublasCreate(&cublas), "eps cublasCreate");
        const Sz b = static_cast<Sz>(max_b);
        const Sz mt = static_cast<Sz>(max_t);
        const Sz ma = static_cast<Sz>(max_a);
        const bool bf16 = (prec == EpsilonPrecision::Bf16);
        auto mal = [&](auto*& ptr, Sz n) {
            eps_ck(cudaMalloc(&ptr, n * sizeof(*ptr)), "eps ws malloc");
            track_alloc(ptr);
        };
        const Sz max_pack = std::max<Sz>(
            {b * kProjInG,
             b * 4U * kProjInP,
             b * 34U * kProjInT,
             b * kMaxEv * kProjInE,
             mt * kProjInC}
        );
        if (bf16) {
            mal(pack_bf16, max_pack);
            mal(h_norm_bf16, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
            mal(attn_bf16, b * kMaxSeq * kAttnDim);
            mal(ffn_mid_bf16, b * kMaxSeq * kFfn);
            mal(states_bf16, b * kFixed * kHidden);
            mal(cand_tile_bf16, mt * kHidden);
            mal(cand_attn_bf16, mt * kAttnDim);
            mal(cand_ffn_bf16, mt * kFfn);
        } else {
            mal(pack_f32, max_pack);
        }
        mal(g_in_f32, ma * 768U);
        eps_ck(cudaMemset(g_in_f32, 0, ma * 768U * sizeof(float)), "eps ws zero g_in_f32");
        mal(g_out, b * kHidden);
        mal(p_out, b * 4U * kHidden);
        mal(t_out, b * 34U * kHidden);
        mal(e_out, b * kMaxEv * kHidden);
        mal(h0, b * kMaxSeq * kHidden);
        mal(h_norm, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
        mal(qkv, b * kMaxSeq * 384U);
        mal(attn_f32, b * kMaxSeq * kAttnDim);
        mal(ffn_mid, b * kMaxSeq * kFfn);
        mal(h_fixed, b * kFixed * kHidden);
        mal(states, b * kFixed * kHidden);
        mal(cand_start, mt * kHidden);
        mal(cand_tile, mt * kHidden);
        mal(cand_q, mt * kAttnDim);
        mal(cand_kv, b * kFixed * kHidden);
        mal(cand_attn, mt * kAttnDim);
        mal(cand_ffn, mt * kFfn);
        mal(cand_z, mt * kHidden);
        mal(B_val, mt);
        mal(g_hid, ma * kHidden);
        mal(delta_val, ma);
    }

    ~EpsilonNetWorkspace() {
        for (void* p : allocs) {
            if (p != nullptr)
                (void)cudaFree(p);
        }
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
    }

    void gemm(
        int m_out,
        int n_rows,
        int k_in,
        const EpsilonNetWeights::LinW& w,
        const float* x_f32,
        const Bf16* x_bf16,
        float* y_f32,
        float beta = 0.0F
    ) {
        if (n_rows <= 0)
            return;
        const float alpha = 1.0F;
        if (prec == EpsilonPrecision::Bf16 && x_bf16 != nullptr && w.bf16 != nullptr) {
            eps_ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.bf16,
                    CUDA_R_16BF,
                    k_in,
                    x_bf16,
                    CUDA_R_16BF,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "eps gemm bf16"
            );
        } else {
            const bool use_tf32 =
                (prec == EpsilonPrecision::Tf32) || (prec == EpsilonPrecision::Bf16);
            const cublasComputeType_t ctype =
                use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC;
            const cublasGemmAlgo_t algo =
                use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
            eps_ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.f32,
                    CUDA_R_32F,
                    k_in,
                    x_f32,
                    CUDA_R_32F,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    ctype,
                    algo
                ),
                "eps gemm f32"
            );
        }
    }
};

EpsilonNetWeights* create_epsilon_weights(const std::string& weights_bin, bool need_bf16) {
    auto* w = new EpsilonNetWeights();
    try {
        w->load(weights_bin, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_epsilon_weights(EpsilonNetWeights* w) {
    delete w;
}

EpsilonNetWorkspace* create_epsilon_workspace(int max_batch, EpsilonPrecision prec) {
    auto* ws = new EpsilonNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_epsilon_workspace(EpsilonNetWorkspace* ws) {
    delete ws;
}

void allocate_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf, int max_batch) {
    buf = EpsilonBatchDeviceBuf{};
    try {
        buf.max_b = max_batch;
        buf.max_trans_tot = max_batch * kMaxTransPerGame;
        buf.max_act_tot = max_batch * kMaxActPerGame;
        const Sz b = static_cast<Sz>(max_batch);
        const Sz mt = static_cast<Sz>(buf.max_trans_tot);
        const Sz ma = static_cast<Sz>(buf.max_act_tot);
        auto mal = [](auto*& p, Sz n) {
            eps_ck(cudaMalloc(&p, n * sizeof(*p)), "eps batch buf malloc");
            eps_ck(cudaMemset(p, 0, n * sizeof(*p)), "eps batch buf memset");
        };
        mal(buf.active_lanes, b);
        mal(buf.active_count, 1U);
        mal(buf.meta_counters, 3U);
        buf.max_ev_len = buf.meta_counters + 0;
        buf.total_trans = buf.meta_counters + 1;
        buf.total_act = buf.meta_counters + 2;
        mal(buf.round_cat, b * kRoundCatW);
        mal(buf.round_scalar, b);
        mal(buf.seat_cat, b * 4U * kSeatCatW);
        mal(buf.seat_scalar, b * 4U * 2U);
        mal(buf.tile_cat, b * 34U * kTileCatW);
        mal(buf.event_cat, b * kMaxEv * kEventCatW);
        mal(buf.event_scalar, b * kMaxEv);
        mal(buf.event_count, b);
        mal(buf.relation_attr, b * kMaxSeq * 9U);
        mal(buf.rel_codes, b * kMaxSeq * kMaxSeq * 2U);
        mal(buf.trans_off, b);
        mal(buf.trans_cnt, b);
        mal(buf.trans_batch, mt);
        mal(buf.trans_cat, mt * kTransCatW);
        mal(buf.trans_scalar, mt * 6U);
        mal(buf.trans_code, mt * kFixed);
        mal(buf.discard_exact, mt * 8U);
        mal(buf.act_off, b);
        mal(buf.act_cnt, b);
        mal(buf.action_col, ma * 6U);
        mal(buf.action_exact, ma * 10U);
        mal(buf.prior, ma);
        mal(buf.act_mahcu_id, ma);
        mal(buf.act_scores, ma);
        mal(buf.chosen_idx, b);
        mal(buf.is_trivial, b);
        mal(buf.trivial_mahcu_act, b);
    } catch (...) {
        free_epsilon_batch_buf(buf);
        throw;
    }
}

void free_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf) {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(buf.active_lanes);
    fr(buf.active_count);
    fr(buf.meta_counters);
    buf.max_ev_len = nullptr;
    buf.total_trans = nullptr;
    buf.total_act = nullptr;
    fr(buf.round_cat);
    fr(buf.round_scalar);
    fr(buf.seat_cat);
    fr(buf.seat_scalar);
    fr(buf.tile_cat);
    fr(buf.event_cat);
    fr(buf.event_scalar);
    fr(buf.event_count);
    fr(buf.relation_attr);
    fr(buf.rel_codes);
    fr(buf.trans_off);
    fr(buf.trans_cnt);
    fr(buf.trans_batch);
    fr(buf.trans_cat);
    fr(buf.trans_scalar);
    fr(buf.trans_code);
    fr(buf.discard_exact);
    fr(buf.act_off);
    fr(buf.act_cnt);
    fr(buf.action_col);
    fr(buf.action_exact);
    fr(buf.prior);
    fr(buf.act_mahcu_id);
    fr(buf.act_scores);
    fr(buf.chosen_idx);
    fr(buf.is_trivial);
    fr(buf.trivial_mahcu_act);
}

void run_epsilon_net_forward(
    const EpsilonNetWeights& w,
    EpsilonNetWorkspace& ws,
    const EpsilonForwardArgs& a,
    cudaStream_t stream
) {
    const int B = a.active_b;
    const int max_ev = a.max_ev;
    const int S = kFixed + max_ev;
    const int T_tot = a.total_trans;
    const int A_tot = a.total_act;
    if (B <= 0)
        return;
    const auto& buf = *a.buf;
    const bool bf16 = (ws.prec == EpsilonPrecision::Bf16);
    eps_ck_bl(cublasSetStream(ws.cublas, stream), "eps setStream");

    auto bias_act_res = [&](float* y,
                            const float* bias,
                            float* res,
                            Bf16* out_bf,
                            int rows,
                            int cols,
                            bool silu,
                            bool write_to_res = false) {
        launch_eps_bias_act_res(
            {y, bias, res, out_bf, rows, cols, silu, bf16, write_to_res},
            stream
        );
    };

    // 1. State Token Embeddings (ROUND, SEAT, TILE, EVENT -> H0[B, S, 256])
    launch_eps_pack_tokens(
        {buf.round_cat,
         w.tabG,
         buf.round_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B,
         0,
         0,
         nullptr},
        256U,
        stream
    );
    ws.gemm(kHidden, B, kProjInG, w.projG, ws.pack_f32, ws.pack_bf16, ws.g_out);

    launch_eps_pack_tokens(
        {buf.seat_cat,
         w.tabP,
         buf.seat_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B * 4,
         1,
         0,
         nullptr},
        256U,
        stream
    );
    ws.gemm(kHidden, B * 4, kProjInP, w.projP, ws.pack_f32, ws.pack_bf16, ws.p_out);

    launch_eps_pack_tokens(
        {buf.tile_cat, w.tabT, nullptr, nullptr, ws.pack_f32, ws.pack_bf16, B * 34, 2, 0, nullptr},
        128U,
        stream
    );
    ws.gemm(kHidden, B * 34, kProjInT, w.projT, ws.pack_f32, ws.pack_bf16, ws.t_out);

    if (max_ev > 0) {
        launch_eps_pack_tokens(
            {buf.event_cat,
             w.tabE,
             buf.event_scalar,
             nullptr,
             ws.pack_f32,
             ws.pack_bf16,
             B * max_ev,
             3,
             max_ev,
             buf.event_count},
            128U,
            stream
        );
        ws.gemm(kHidden, B * max_ev, kProjInE, w.projE, ws.pack_f32, ws.pack_bf16, ws.e_out);
    }

    launch_eps_scatter_h0(
        {ws.g_out,
         ws.p_out,
         ws.t_out,
         ws.e_out,
         w.projG.bias,
         w.projP.bias,
         w.projT.bias,
         w.projE.bias,
         buf.event_count,
         ws.h0,
         B,
         max_ev,
         bf16},
        stream
    );

    // 2. encoder0 (8xQ SMEM Flash K/V + fused bias+res+RMSNorm + fixed-39 extract!)
    {
        const auto& e0 = w.enc[0];
        const auto& e1 = w.enc[1];
        launch_eps_rmsnorm_256(
            {ws.h0, e0.attn_norm, ws.h_norm, ws.h_norm_bf16, B * S, false},
            stream
        );
        ws.gemm(384, B * S, kHidden, e0.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        launch_eps_rel_attn(
            {ws.qkv,
             e0.qkv.bias,
             e0.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             S,
             S},
            stream
        );
        ws.gemm(kHidden, B * S, kAttnDim, e0.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e0.out.bias,
             ws.h0,
             e0.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * S,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, B * S, kHidden, e0.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e0.up.bias, nullptr, ws.ffn_mid_bf16, B * S, kFfn, true);
        ws.gemm(kHidden, B * S, kFfn, e0.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e0.down.bias,
             ws.h0,
             e1.attn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             ws.h_fixed,
             B * S,
             S,
             true},
            stream
        );
    }

    // 3. encoder1 (queries = 39 fixed ONLY, keys/vals = ALL S tokens; 8xQ SMEM Flash + fused norms!)
    {
        const auto& e1 = w.enc[1];
        ws.gemm(384, B * S, kHidden, e1.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        launch_eps_rel_attn(
            {ws.qkv,
             e1.qkv.bias,
             e1.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             kFixed,
             S},
            stream
        );
        ws.gemm(kHidden, B * kFixed, kAttnDim, e1.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e1.out.bias,
             ws.h_fixed,
             e1.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * kFixed,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, B * kFixed, kHidden, e1.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e1.up.bias, nullptr, ws.ffn_mid_bf16, B * kFixed, kFfn, true);
        ws.gemm(kHidden, B * kFixed, kFfn, e1.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        // 4. finalNorm fused with residual add -> states[B, 39, 256]
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             e1.down.bias,
             ws.h_fixed,
             w.final_gain,
             ws.states,
             ws.states_bf16,
             nullptr,
             B * kFixed,
             0,
             false},
            stream
        );
    }

    // 5. CandidateLayer (ragged T_tot transitions x 39 fixed tokens, fused res+RMSNorm!)
    if (T_tot > 0 && A_tot > 0) {
        launch_eps_pack_tokens(
            {buf.trans_cat,
             w.cand_tab,
             buf.trans_scalar,
             buf.discard_exact,
             ws.pack_f32,
             ws.pack_bf16,
             T_tot,
             4,
             0,
             nullptr},
            256U,
            stream
        );
        ws.gemm(kHidden, T_tot, kProjInC, w.cand_proj, ws.pack_f32, ws.pack_bf16, ws.cand_start);
        bias_act_res(ws.cand_start, w.cand_proj.bias, nullptr, nullptr, T_tot, kHidden, false);

        launch_eps_gather_tile_state(
            {ws.states, buf.trans_cat, buf.trans_batch, ws.cand_tile, ws.cand_tile_bf16, T_tot},
            stream
        );
        ws.gemm(
            kHidden,
            T_tot,
            kHidden,
            w.cand_tile_entry,
            ws.cand_tile,
            ws.cand_tile_bf16,
            ws.h_norm
        );
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             nullptr,
             ws.cand_start,
             w.cand_qnorm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kAttnDim, T_tot, kHidden, w.cand_q, ws.h_norm, ws.h_norm_bf16, ws.cand_q);
        ws.gemm(256, B * kFixed, kHidden, w.cand_kv, ws.states, ws.states_bf16, ws.cand_kv);

        launch_eps_cand_cross_attn(
            {ws.cand_q,
             w.cand_q.bias,
             ws.cand_kv,
             w.cand_kv.bias,
             w.cand_code_k,
             w.cand_code_v,
             buf.trans_code,
             buf.trans_batch,
             ws.cand_attn,
             ws.cand_attn_bf16,
             T_tot,
             false},
            stream
        );
        ws.gemm(kHidden, T_tot, kAttnDim, w.cand_out, ws.cand_attn, ws.cand_attn_bf16, ws.h_norm);
        launch_eps_bias_res_rmsnorm_256(
            {ws.h_norm,
             w.cand_out.bias,
             ws.cand_start,
             w.cand_ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kFfn, T_tot, kHidden, w.cand_up, ws.h_norm, ws.h_norm_bf16, ws.cand_ffn);
        bias_act_res(ws.cand_ffn, w.cand_up.bias, nullptr, ws.cand_ffn_bf16, T_tot, kFfn, true);
        ws.gemm(kHidden, T_tot, kFfn, w.cand_down, ws.cand_ffn, ws.cand_ffn_bf16, ws.cand_z);
        // 6. DiscardValue -> B_val[T_tot] (always FP32/TF32 head for tight value margins!)
        launch_eps_bias_res_rmsnorm_256(
            {ws.cand_z,
             w.cand_down.bias,
             ws.cand_start,
             w.dv_norm,
             ws.h_norm,
             nullptr,
             nullptr,
             T_tot,
             0,
             true},
            stream
        );
        ws.gemm(kHidden, T_tot, kHidden, w.dv_hid, ws.h_norm, nullptr, ws.cand_tile);
        launch_eps_discard_value(
            {ws.cand_tile,
             w.dv_hid.bias,
             w.dv_out,
             w.dv_exact,
             buf.discard_exact,
             ws.B_val,
             T_tot,
             false},
            stream
        );

        // 7. ValueGraphHead -> Delta[A_tot] (always FP32/TF32 head!) -> Greedy.argmax!
        launch_eps_prep_gates(
            {ws.cand_start,
             ws.B_val,
             ws.states,
             w.g_norm,
             buf.trans_off,
             buf.act_off,
             buf.act_cnt,
             buf.action_col,
             ws.g_in_f32,
             nullptr,
             B,
             false},
            stream
        );
        ws.gemm(kHidden, A_tot, 768, w.g_hid, ws.g_in_f32, nullptr, ws.g_hid);
        launch_eps_gate_delta(
            {ws.g_hid,
             w.g_hid.bias,
             w.g_kind_off,
             w.g_exact_proj,
             w.g_out,
             w.g_out_bias,
             w.g_exact_out,
             buf.action_col,
             buf.action_exact,
             ws.delta_val,
             A_tot,
             false},
            stream
        );
    }

    launch_eps_compose_greedy(
        {ws.B_val,
         ws.delta_val,
         buf.prior,
         buf.trans_off,
         buf.act_off,
         buf.act_cnt,
         buf.action_col,
         buf.act_mahcu_id,
         buf.active_lanes,
         buf.is_trivial,
         buf.trivial_mahcu_act,
         buf.act_scores,
         buf.chosen_idx,
         a.mahcu_actions_out,
         B},
        stream
    );
}

}  // namespace hydra3::ext::epsilon_detail
