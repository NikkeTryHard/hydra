#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {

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

}  // namespace hydra3::ext::epsilon_detail
