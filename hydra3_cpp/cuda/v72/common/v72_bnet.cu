#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "v72_bnet_host_detail.cuh"
#include "v72_bnet_kernels.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

void BNetV72Params::allocate_and_init(const BNetV72Config& c, U64 seed) {
    validate_bnet_config(c);
    free_all();
    cfg = c;
    const Sz D = static_cast<Sz>(c.width);
    const Sz F = static_cast<Sz>(c.swiglu_ff);
    Sz cur = 0U;
    auto add = [&](Sz n) {
        cur = align_up(cur, kAlign);
        const Sz off = cur;
        cur += n;
        return off;
    };
    o_enc_proj = add(D * static_cast<Sz>(c.enc_width));
    o_ctx_proj = add(D * 152U);
    o_blk_pos = add(static_cast<Sz>(kBNetBlocks) * D);
    for (int l = 0; l < c.depth; ++l) {
        o_ln1_g[l] = add(D);
        o_wqkv[l] = add(3U * D * D);
        o_wo[l] = add(D * D);
        o_ln2_g[l] = add(D);
        o_wup[l] = add(2U * F * D);
        o_wdown[l] = add(D * F);
    }
    o_lnf_g = add(D);
    o_wout = add(16U * D);
    o_bout = add(16U);
    o_sf_ws = add(static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width));
    o_sf_wt = add(static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width));
    o_sf_bred = add(8U);
    total_numel = align_up(cur, kAlign);

    ck_c(cudaMalloc(&master_f32, total_numel * 4U), "bnet f32");
    ck_c(cudaMalloc(&weight_bf16, total_numel * 2U), "bnet bf16");
    ck_c(cudaMalloc(&grad_f32, total_numel * 4U), "bnet grad");
    ck_c(cudaMalloc(&adam_m, total_numel * 4U), "bnet m");
    ck_c(cudaMalloc(&adam_v, total_numel * 4U), "bnet v");
    ck_c(cudaMalloc(&d_gnorm_sq4, 4U * 4U), "bnet gn");
    ck_c(cudaMalloc(&d_nonfinite, 4U), "bnet nf");
    ck_c(cudaMemset(grad_f32, 0, total_numel * 4U), "bnet zgrad");
    ck_c(cudaMemset(adam_m, 0, total_numel * 4U), "bnet zm");
    ck_c(cudaMemset(adam_v, 0, total_numel * 4U), "bnet zv");

    std::vector<float> h(total_numel, 0.0F);
    std::mt19937_64 rng(seed);
    auto fill_n = [&](Sz off, Sz n, float sd) {
        std::normal_distribution<float> nd(0.0F, sd);
        for (Sz i = 0U; i < n; ++i) {
            h[off + i] = nd(rng);
        }
    };
    const float rs = 1.0F / std::sqrt(2.0F * static_cast<float>(c.depth));
    fill_n(
        o_enc_proj,
        D * static_cast<Sz>(c.enc_width),
        1.0F / std::sqrt(static_cast<float>(c.enc_width))
    );
    fill_n(o_ctx_proj, D * 152U, 1.0F / std::sqrt(152.0F));
    fill_n(o_blk_pos, static_cast<Sz>(kBNetBlocks) * D, 0.02F);
    for (int l = 0; l < c.depth; ++l) {
        std::fill_n(h.data() + o_ln1_g[l], D, 1.0F);
        std::fill_n(h.data() + o_ln2_g[l], D, 1.0F);
        fill_n(o_wqkv[l], 3U * D * D, 1.0F / std::sqrt(static_cast<float>(D)));
        fill_n(o_wo[l], D * D, rs / std::sqrt(static_cast<float>(D)));
        fill_n(o_wup[l], 2U * F * D, 1.0F / std::sqrt(static_cast<float>(D)));
        fill_n(o_wdown[l], D * F, rs / std::sqrt(static_cast<float>(F)));
    }
    std::fill_n(h.data() + o_lnf_g, D, 1.0F);
    fill_n(o_wout, 16U * D, 1.0F / std::sqrt(static_cast<float>(D)));
    if (c.enable_seat_face_res) {
        const float sf_sd = 0.5F / std::sqrt(static_cast<float>(c.enc_width));
        fill_n(o_sf_ws, static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width), sf_sd);
        fill_n(o_sf_wt, static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width), sf_sd);
    }

    ck_c(cudaMemcpy(master_f32, h.data(), total_numel * 4U, cudaMemcpyHostToDevice), "bnet h2d");
    sync_bf16(nullptr);
    ck_c(cudaDeviceSynchronize(), "bnet init sync");
}

void BNetV72Params::free_all() noexcept {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(master_f32);
    fr(weight_bf16);
    fr(grad_f32);
    fr(adam_m);
    fr(adam_v);
    fr(d_gnorm_sq4);
    fr(d_nonfinite);
    total_numel = 0U;
}

void BNetV72Params::zero_grad(cudaStream_t stream) {
    ck_c(cudaMemsetAsync(grad_f32, 0, total_numel * 4U, stream), "bnet zero_grad");
}

void BNetV72Params::sync_bf16(cudaStream_t stream) {
    launch_v72_f32_to_bf16(master_f32, weight_bf16, total_numel, stream);
}

namespace {

struct BNetSlice {
    std::string name;
    Sz offset = 0U;
    Sz numel = 0U;
    bool optional = false;
};

std::vector<BNetSlice> bnet_slices(const BNetV72Params& p) {
    const Sz D = static_cast<Sz>(p.cfg.width);
    const Sz F = static_cast<Sz>(p.cfg.swiglu_ff);
    std::vector<BNetSlice> out;
    out.push_back({"bnet.enc_proj", p.o_enc_proj, D * static_cast<Sz>(p.cfg.enc_width), false});
    out.push_back({"bnet.ctx_proj", p.o_ctx_proj, D * 152U, false});
    out.push_back({"bnet.blk_pos", p.o_blk_pos, static_cast<Sz>(kBNetBlocks) * D, false});
    for (int l = 0; l < p.cfg.depth; ++l) {
        const std::string pre = "bnet.l" + std::to_string(l) + ".";
        out.push_back({pre + "ln1_g", p.o_ln1_g[l], D, false});
        out.push_back({pre + "wqkv", p.o_wqkv[l], 3U * D * D, false});
        out.push_back({pre + "wo", p.o_wo[l], D * D, false});
        out.push_back({pre + "ln2_g", p.o_ln2_g[l], D, false});
        out.push_back({pre + "wup", p.o_wup[l], 2U * F * D, false});
        out.push_back({pre + "wdown", p.o_wdown[l], D * F, false});
    }
    out.push_back({"bnet.lnf_g", p.o_lnf_g, D, false});
    out.push_back({"bnet.wout", p.o_wout, 16U * D, false});
    out.push_back({"bnet.bout", p.o_bout, 16U, false});
    out.push_back(
        {"bnet.sf_ws",
         p.o_sf_ws,
         static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(p.cfg.enc_width),
         true}
    );
    out.push_back(
        {"bnet.sf_wt",
         p.o_sf_wt,
         static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(p.cfg.enc_width),
         true}
    );
    out.push_back({"bnet.sf_bred", p.o_sf_bred, 8U, true});
    return out;
}

struct BNetPosixFdGuard {
    int fd = -1;

    explicit BNetPosixFdGuard(int f) noexcept : fd(f) {}

    ~BNetPosixFdGuard() noexcept {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
        }
    }

    BNetPosixFdGuard(const BNetPosixFdGuard&) = delete;
    BNetPosixFdGuard& operator=(const BNetPosixFdGuard&) = delete;
};

void bnet_posix_write_all(int fd, const void* data, Sz bytes, const std::string& path) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    Sz written = 0U;
    while (written < bytes) {
        const ssize_t n = ::write(fd, p + written, bytes - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "bnet save_safetensors: write failed on " + path + ": " + std::strerror(errno)
            );
        }
        if (n == 0) {
            throw std::runtime_error("bnet save_safetensors: short write on " + path);
        }
        written += static_cast<Sz>(n);
    }
}

}  // namespace

void BNetV72Params::save_safetensors(const std::string& path) const {
    std::vector<float> h(total_numel);
    ck_c(
        cudaMemcpy(h.data(), master_f32, total_numel * sizeof(float), cudaMemcpyDeviceToHost),
        "bnet save d2h"
    );
    const auto sl = bnet_slices(*this);
    for (const auto& s : sl) {
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "bnet save_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k)
                );
            }
        }
    }
    std::ostringstream hdr;
    hdr << "{";
    Sz bo = 0U;
    for (Sz i = 0U; i < sl.size(); ++i) {
        const Sz nb = sl[i].numel * sizeof(float);
        if (i > 0U) {
            hdr << ",";
        }
        hdr << "\"" << sl[i].name << "\":{\"dtype\":\"F32\",\"shape\":[" << sl[i].numel
            << "],\"data_offsets\":[" << bo << "," << (bo + nb) << "]}";
        bo += nb;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8U) != 0U) {
        hs.push_back(' ');
    }
    const U64 hlen = static_cast<U64>(hs.size());
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    BNetPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "bnet save_safetensors: open failed: " + tmp_path + ": " + std::strerror(errno)
        );
    }
    try {
        bnet_posix_write_all(guard.fd, &hlen, 8U, tmp_path);
        bnet_posix_write_all(guard.fd, hs.data(), hs.size(), tmp_path);
        for (const auto& s : sl) {
            bnet_posix_write_all(guard.fd, h.data() + s.offset, s.numel * sizeof(float), tmp_path);
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

void BNetV72Params::load_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("bnet load_safetensors: cannot open: " + path);
    }
    U64 hlen = 0ULL;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in.good() || hlen == 0ULL || hlen > (16ULL << 20U)) {
        throw std::runtime_error("bnet load_safetensors: bad header len");
    }
    std::string hs(static_cast<Sz>(hlen), '\0');
    in.read(hs.data(), static_cast<std::streamsize>(hlen));
    if (!in.good()) {
        throw std::runtime_error("bnet load_safetensors: truncated header in " + path);
    }
    const std::streamoff base = static_cast<std::streamoff>(8ULL + hlen);
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    const Sz payload_bytes = (file_end >= base) ? static_cast<Sz>(file_end - base) : 0U;

    std::vector<float> h(total_numel, 0.0F);
    for (const auto& s : bnet_slices(*this)) {
        const std::string key = "\"" + s.name + "\":";
        const Sz pos = hs.find(key);
        if (pos == std::string::npos) {
            if (s.optional) {
                continue;
            }
            throw std::runtime_error("bnet load_safetensors: missing " + s.name);
        }
        const Sz op = hs.find("\"data_offsets\":[", pos);
        if (op == std::string::npos) {
            throw std::runtime_error("bnet load_safetensors: malformed " + s.name);
        }
        const Sz lb = op + 16U;
        const Sz cm = hs.find(',', lb);
        if (cm == std::string::npos || cm <= lb) {
            throw std::runtime_error("bnet load_safetensors: malformed offsets on " + s.name);
        }
        const Sz rb = hs.find(']', cm);
        if (rb == std::string::npos || rb <= cm + 1U) {
            throw std::runtime_error("bnet load_safetensors: malformed offsets on " + s.name);
        }
        const Sz b0 = std::stoull(hs.substr(lb, cm - lb));
        const Sz b1 = std::stoull(hs.substr(cm + 1U, rb - cm - 1U));
        if (b1 < b0 || (b1 - b0) != s.numel * sizeof(float) || b1 > payload_bytes) {
            throw std::runtime_error("bnet load_safetensors: size mismatch on " + s.name);
        }
        in.seekg(base + static_cast<std::streamoff>(b0), std::ios::beg);
        in.read(
            reinterpret_cast<char*>(h.data() + s.offset),
            static_cast<std::streamsize>(s.numel * sizeof(float))
        );
        if (!in.good()) {
            throw std::runtime_error("bnet load_safetensors: truncated data on " + s.name);
        }
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "bnet load_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k) + " in " + path
                );
            }
        }
    }
    ck_c(
        cudaMemcpy(master_f32, h.data(), total_numel * sizeof(float), cudaMemcpyHostToDevice),
        "bnet load h2d"
    );
    sync_bf16(nullptr);
    ck_c(cudaDeviceSynchronize(), "bnet load sync");
}

void BNetV72Workspace::allocate(const BNetV72Config& c, int max_b) {
    validate_bnet_config(c);
    free_all();
    cfg = c;
    max_batch = max_b;
    ck_b(cublasCreate(&cublas), "bnet cublasCreate");
    const Sz B = static_cast<Sz>(max_b);
    const Sz R = B * static_cast<Sz>(kBNetBlocks);
    const Sz D = static_cast<Sz>(c.width);
    const Sz F = static_cast<Sz>(c.swiglu_ff);
    const Sz H = static_cast<Sz>(c.heads);

    Sz bytes = 0U;
    auto res = [&](Sz elems, Sz esz) {
        bytes = align_up(bytes, 128U);
        const Sz off = bytes;
        bytes += elems * esz;
        return off;
    };
    const Sz o_em = res(B * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_cd = res(B * D, 2U);
    const Sz o_ci = res(R * 152U, 2U);
    Sz o_xb[7]{}, o_l1[6]{}, o_l1r[6]{}, o_qkv[6]{}, o_ao[6]{}, o_ap[6]{};
    Sz o_xm[6]{}, o_l2[6]{}, o_l2r[6]{}, o_gu[6]{}, o_fa[6]{};
    Sz o_kvk[6]{}, o_kvv[6]{};
    for (int l = 0; l <= c.depth; ++l) {
        o_xb[l] = res(R * D, 2U);
    }
    for (int l = 0; l < c.depth; ++l) {
        o_l1[l] = res(R * D, 2U);
        o_l1r[l] = res(R, 4U);
        o_qkv[l] = res(R * 3U * D, 2U);
        o_ao[l] = res(R * D, 2U);
        o_ap[l] = res(B * H * 12U * 12U, 4U);
        o_xm[l] = res(R * D, 2U);
        o_l2[l] = res(R * D, 2U);
        o_l2r[l] = res(R, 4U);
        o_gu[l] = res(R * 2U * F, 2U);
        o_fa[l] = res(R * F, 2U);
        o_kvk[l] = res(R * D, 2U);
        o_kvv[l] = res(R * D, 2U);
    }
    const Sz o_xf = res(R * D, 2U);
    const Sz o_lfr = res(R, 4U);
    const Sz o_bl = res(R * 16U, 4U);
    const Sz o_l37 = res(B * 148U, 4U);
    const Sz o_sfz = res(B * 4U * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_sft = res(B * 34U * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_sfsp = res(B * 4U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sftp = res(B * 34U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sfr = res(B * 148U, 4U);
    const Sz o_dsfsp = res(B * 4U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_dsftp = res(B * 34U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sp = res(B * 148U, 4U);
    const Sz o_sr = res(B * 4U, 4U);
    const Sz o_sseed = res(1U, 8U);
    const Sz o_stemp = res(1U, 4U);
    const Sz o_sc = res(B * 152U, 2U);
    const Sz o_st = res(B * D, 2U);
    const Sz o_sl = res(B * 16U, 4U);
    const Sz o_dbl = res(R * 16U, 4U);
    const Sz o_dxc = res(R * D, 2U);
    // d_tmp_d is aliased for [B, 34, kBNetSfRank] BF16 during seat-face backward (V72-9).
    const Sz o_dtd =
        res(B * std::max<Sz>(static_cast<Sz>(kBNetBlocks) * D, 34U * static_cast<Sz>(kBNetSfRank)),
            2U);
    const Sz o_dqkv = res(R * 3U * D, 2U);
    const Sz o_dgu = res(R * 2U * F, 2U);
    const Sz o_dfa = res(R * F, 2U);
    const Sz o_dl2 = res(2U, 4U);

    arena_bytes = align_up(bytes, 256U);
    ck_c(cudaMalloc(&arena, arena_bytes), "bnet arena");
    ck_c(cudaMemset(arena, 0, arena_bytes), "bnet zero arena");
    auto* base = static_cast<std::uint8_t*>(arena);
    auto pb = [&](Sz o) {
        return reinterpret_cast<Bf16*>(base + o);
    };
    auto pf = [&](Sz o) {
        return reinterpret_cast<float*>(base + o);
    };

    enc_mean_bf16 = pb(o_em);
    cond_bf16 = pb(o_cd);
    ctx_in_bf16 = pb(o_ci);
    for (int l = 0; l <= c.depth; ++l) {
        x_blk[l] = pb(o_xb[l]);
    }
    for (int l = 0; l < c.depth; ++l) {
        ln1_out[l] = pb(o_l1[l]);
        ln1_rstd[l] = pf(o_l1r[l]);
        qkv[l] = pb(o_qkv[l]);
        attn_out[l] = pb(o_ao[l]);
        attn_probs[l] = pf(o_ap[l]);
        x_mid[l] = pb(o_xm[l]);
        ln2_out[l] = pb(o_l2[l]);
        ln2_rstd[l] = pf(o_l2r[l]);
        ffn_gu[l] = pb(o_gu[l]);
        ffn_act[l] = pb(o_fa[l]);
        kv_cache_k[l] = pb(o_kvk[l]);
        kv_cache_v[l] = pb(o_kvv[l]);
    }
    x_final = pb(o_xf);
    lnf_rstd = pf(o_lfr);
    block_logits = pf(o_bl);
    logits_4x37 = pf(o_l37);
    sf_zones_bf16 = pb(o_sfz);
    sf_tiles_bf16 = pb(o_sft);
    sf_seat_p = pf(o_sfsp);
    sf_tile_p = pf(o_sftp);
    sf_res_4x37 = pf(o_sfr);
    d_sf_seat_p = pf(o_dsfsp);
    d_sf_tile_p = pf(o_dsftp);
    sample_prefix = pf(o_sp);
    sample_rem_row = pf(o_sr);
    d_sample_seed = reinterpret_cast<U64*>(base + o_sseed);
    d_sample_inv_temp = pf(o_stemp);
    step_ctx_bf16 = pb(o_sc);
    step_tok_bf16 = pb(o_st);
    step_logits16 = pf(o_sl);
    d_block_logits = pf(o_dbl);
    d_x_cur = pb(o_dxc);
    d_tmp_d = pb(o_dtd);
    d_qkv = pb(o_dqkv);
    d_ffn_gu = pb(o_dgu);
    d_ffn_act = pb(o_dfa);
    d_loss_out = pf(o_dl2);
    ck_c(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "bnet cap stream");
}

void BNetV72Workspace::free_all() noexcept {
    if (sample_graph_exec != nullptr) {
        (void)cudaGraphExecDestroy(sample_graph_exec);
        sample_graph_exec = nullptr;
    }
    if (capture_stream != nullptr) {
        (void)cudaStreamDestroy(capture_stream);
        capture_stream = nullptr;
    }
    cg_params_ptr = nullptr;
    cg_enc_ptr = nullptr;
    cg_rows_ptr = nullptr;
    cg_cols_ptr = nullptr;
    cg_forbid_ptr = nullptr;
    cg_worlds_ptr = nullptr;
    cg_num_worlds = 0;
    cg_broadcast = false;
    if (arena != nullptr) {
        (void)cudaFree(arena);
        arena = nullptr;
    }
    if (cublas != nullptr) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
    arena_bytes = 0U;
}

}  // namespace hydra3::v72
