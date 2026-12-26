#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr Sz kAlignElems = 32U;  // 128 bytes for FP32, 64 bytes for BF16

constexpr Sz align_up(Sz n, Sz a) noexcept {
    return (n + a - 1U) / a * a;
}

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

bool is_no_wd_region_b_param(const V72TensorSlice& sl) noexcept {
    const std::string& name = sl.name;
    if (sl.shape.size() < 2U && name != "scorer.w_out") {
        return true;
    }
    if (name.find("gamma") != std::string::npos || name.find("alpha_sb") != std::string::npos ||
        name.find("b_graph") != std::string::npos || name.find("attnres.q.") != std::string::npos ||
        name.rfind("rec.loop_emb.", 0U) == 0U || name == "critic.pma_seeds" ||
        name == "scorer.null_prim" || name == "scorer.null_seat" || name == "scorer.edit_red_emb" ||
        name == "belief.b1_bias" || name == "belief.b_b2_wait" || name == "belief.b_b2_danger" ||
        name == "event_gru.dw1_b" || name == "event_gru.dw2_b" || name == "event_gru.gru_bx" ||
        name == "event_gru.gru_bh") {
        return true;
    }
    const Sz dot = name.rfind('.');
    if (dot != std::string::npos && dot + 1U < name.size()) {
        const std::string leaf = name.substr(dot + 1U);
        return (leaf == "b" || leaf.rfind("b_", 0U) == 0U);
    }
    return false;
}

struct SliceRadiusArgs {
    const float* weight_f32 = nullptr;
    float* radii_out = nullptr;
    int rows = 0;
    int slice_cols = 0;
    int full_cols = 0;
    int num_slices = 0;
    bool col_slices = false;
};

__global__ void __launch_bounds__(256, 4) v72_compute_slice_frob_radii_kernel(SliceRadiusArgs a) {
    const int sl = static_cast<int>(blockIdx.x);
    if (sl >= a.num_slices) {
        return;
    }
    __shared__ double s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const Sz sc = static_cast<Sz>(a.slice_cols);
    const Sz fc = static_cast<Sz>(a.full_cols);
    const Sz mn = static_cast<Sz>(a.rows) * sc;
    const Sz sl_u = static_cast<Sz>(sl);

    double loc = 0.0;
    for (Sz i = static_cast<Sz>(tid); i < mn; i += 256U) {
        Sz phys = 0U;
        if (a.col_slices) {
            const Sz r = i / sc;
            const Sz c = i - r * sc;
            phys = r * fc + sl_u * sc + c;
        } else {
            phys = sl_u * mn + i;
        }
        const float w = a.weight_f32[phys];
        loc += static_cast<double>(w) * static_cast<double>(w);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc += __shfl_xor_sync(0xFFFFFFFFU, loc, off);
    }
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = loc;
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w];
        }
        a.radii_out[sl] = static_cast<float>(sqrt(tot));
    }
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8U);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string format_shape(const std::vector<Sz>& shape) {
    std::ostringstream os;
    os << "[";
    for (Sz i = 0U; i < shape.size(); ++i) {
        if (i > 0U) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

struct SafetensorsEntry {
    std::string dtype;
    std::vector<Sz> shape;
    Sz b0 = 0U;
    Sz b1 = 0U;
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
};

void skip_json_ws(const std::string& s, Sz& pos) noexcept {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])) != 0) {
        ++pos;
    }
}

std::string parse_json_str(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        throw std::runtime_error("v72 load_safetensors: expected JSON string");
    }
    ++pos;
    std::string out;
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') {
            return out;
        }
        if (ch == '\\') {
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON escape");
            }
            const char esc = s[pos++];
            switch (esc) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(esc);
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    if (pos + 4U > s.size()) {
                        throw std::runtime_error("v72 load_safetensors: invalid \\u escape");
                    }
                    const unsigned long cp = std::stoul(s.substr(pos, 4U), nullptr, 16);
                    pos += 4U;
                    out.push_back(static_cast<char>(cp & 0x7FU));
                    break;
                }
                default:
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(ch);
        }
    }
    throw std::runtime_error("v72 load_safetensors: unterminated JSON string");
}

Sz parse_json_uint(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    const Sz start = pos;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])) != 0) {
        ++pos;
    }
    if (pos == start) {
        throw std::runtime_error("v72 load_safetensors: expected unsigned integer in header");
    }
    return static_cast<Sz>(std::stoull(s.substr(start, pos - start)));
}

std::vector<Sz> parse_json_uint_array(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        throw std::runtime_error("v72 load_safetensors: expected '[' in header");
    }
    ++pos;
    std::vector<Sz> vals;
    skip_json_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return vals;
    }
    while (true) {
        vals.push_back(parse_json_uint(s, pos));
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated array in header");
        }
        if (s[pos] == ']') {
            ++pos;
            return vals;
        }
        if (s[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or ']' in array");
        }
        ++pos;
    }
}

void skip_json_value(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size()) {
        throw std::runtime_error("v72 load_safetensors: unexpected end of JSON header");
    }
    const char ch = s[pos];
    if (ch == '"') {
        (void)parse_json_str(s, pos);
        return;
    }
    if (ch == '{') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return;
        }
        while (true) {
            (void)parse_json_str(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') {
                throw std::runtime_error("v72 load_safetensors: expected ':' in JSON object");
            }
            ++pos;
            skip_json_value(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON object");
            }
            if (s[pos] == '}') {
                ++pos;
                return;
            }
            if (s[pos] != ',') {
                throw std::runtime_error("v72 load_safetensors: expected ',' or '}'");
            }
            ++pos;
        }
    }
    if (ch == '[') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return;
        }
        while (true) {
            skip_json_value(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON array");
            }
            if (s[pos] == ']') {
                ++pos;
                return;
            }
            if (s[pos] != ',') {
                throw std::runtime_error("v72 load_safetensors: expected ',' or ']'");
            }
            ++pos;
        }
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           std::isspace(static_cast<unsigned char>(s[pos])) == 0) {
        ++pos;
    }
}

void parse_json_metadata_obj(
    const std::string& s,
    Sz& pos,
    std::unordered_map<std::string, std::string>* meta_out
) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') {
        skip_json_value(s, pos);
        return;
    }
    ++pos;
    skip_json_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') {
        ++pos;
        return;
    }
    while (true) {
        const std::string mk = parse_json_str(s, pos);
        skip_json_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') {
            throw std::runtime_error("v72 load_safetensors: expected ':' in __metadata__");
        }
        ++pos;
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unexpected end of __metadata__");
        }
        if (s[pos] == '"') {
            const std::string mv = parse_json_str(s, pos);
            if (meta_out != nullptr) {
                (*meta_out)[mk] = mv;
            }
        } else if (s[pos] != '{' && s[pos] != '[') {
            const Sz v0 = pos;
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' &&
                   std::isspace(static_cast<unsigned char>(s[pos])) == 0) {
                ++pos;
            }
            if (meta_out != nullptr && pos > v0) {
                (*meta_out)[mk] = s.substr(v0, pos - v0);
            }
        } else {
            skip_json_value(s, pos);
        }
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated __metadata__");
        }
        if (s[pos] == '}') {
            ++pos;
            return;
        }
        if (s[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or '}' in __metadata__");
        }
        ++pos;
    }
}

template <typename Cfg>
void apply_metadata_privq_fact_a(Cfg& cfg, bool val) noexcept {
    if constexpr (requires { cfg.privq_factorization_a; }) {
        cfg.privq_factorization_a = val;
    } else {
        (void)cfg;
        (void)val;
    }
}

std::unordered_map<std::string, SafetensorsEntry> parse_safetensors_header(
    const std::string& hstr,
    std::unordered_map<std::string, std::string>* meta_out = nullptr
) {
    std::unordered_map<std::string, SafetensorsEntry> entries;
    Sz pos = 0U;
    skip_json_ws(hstr, pos);
    if (pos >= hstr.size() || hstr[pos] != '{') {
        throw std::runtime_error("v72 load_safetensors: header must be a JSON object");
    }
    ++pos;
    skip_json_ws(hstr, pos);
    if (pos < hstr.size() && hstr[pos] == '}') {
        return entries;
    }
    while (true) {
        const std::string key = parse_json_str(hstr, pos);
        skip_json_ws(hstr, pos);
        if (pos >= hstr.size() || hstr[pos] != ':') {
            throw std::runtime_error("v72 load_safetensors: expected ':' after key " + key);
        }
        ++pos;
        if (key == "__metadata__") {
            parse_json_metadata_obj(hstr, pos, meta_out);
        } else {
            skip_json_ws(hstr, pos);
            if (pos >= hstr.size() || hstr[pos] != '{') {
                throw std::runtime_error("v72 load_safetensors: malformed entry " + key);
            }
            ++pos;
            SafetensorsEntry ent{};
            skip_json_ws(hstr, pos);
            if (pos < hstr.size() && hstr[pos] != '}') {
                while (true) {
                    const std::string field = parse_json_str(hstr, pos);
                    skip_json_ws(hstr, pos);
                    if (pos >= hstr.size() || hstr[pos] != ':') {
                        throw std::runtime_error("v72 load_safetensors: malformed field in " + key);
                    }
                    ++pos;
                    if (field == "dtype") {
                        ent.dtype = parse_json_str(hstr, pos);
                        ent.has_dtype = true;
                    } else if (field == "shape") {
                        ent.shape = parse_json_uint_array(hstr, pos);
                        ent.has_shape = true;
                    } else if (field == "data_offsets") {
                        const auto offs = parse_json_uint_array(hstr, pos);
                        if (offs.size() != 2U) {
                            throw std::runtime_error(
                                "v72 load_safetensors: invalid data_offsets on " + key
                            );
                        }
                        ent.b0 = offs[0];
                        ent.b1 = offs[1];
                        ent.has_offsets = true;
                    } else {
                        skip_json_value(hstr, pos);
                    }
                    skip_json_ws(hstr, pos);
                    if (pos >= hstr.size()) {
                        throw std::runtime_error("v72 load_safetensors: unterminated entry " + key);
                    }
                    if (hstr[pos] == '}') {
                        ++pos;
                        break;
                    }
                    if (hstr[pos] != ',') {
                        throw std::runtime_error("v72 load_safetensors: expected ',' in " + key);
                    }
                    ++pos;
                }
            } else if (pos < hstr.size()) {
                ++pos;
            }
            entries.emplace(key, std::move(ent));
        }
        skip_json_ws(hstr, pos);
        if (pos >= hstr.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated top-level header");
        }
        if (hstr[pos] == '}') {
            break;
        }
        if (hstr[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or '}' in header");
        }
        ++pos;
    }
    return entries;
}

struct PosixFdGuard {
    int fd = -1;

    ~PosixFdGuard() {
        if (fd >= 0) {
            (void)::close(fd);
        }
    }

    PosixFdGuard() = default;

    explicit PosixFdGuard(int f) noexcept : fd(f) {}

    PosixFdGuard(const PosixFdGuard&) = delete;
    PosixFdGuard& operator=(const PosixFdGuard&) = delete;
};

void posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path) {
    const auto* ptr = static_cast<const std::uint8_t*>(buf);
    Sz rem = nbytes;
    while (rem > 0U) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "v72 save_safetensors: write error on " + path + ": " + std::strerror(errno)
            );
        }
        if (w == 0) {
            throw std::runtime_error("v72 save_safetensors: short write on " + path);
        }
        ptr += static_cast<Sz>(w);
        rem -= static_cast<Sz>(w);
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ema_update_kernel(float* ema, const float* src, float beta, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float one_m = 1.0F - beta;
    if (idx + 4U <= numel) {
        float4 e = *reinterpret_cast<const float4*>(ema + idx);
        const float4 s = *reinterpret_cast<const float4*>(src + idx);
        e.x = beta * e.x + one_m * s.x;
        e.y = beta * e.y + one_m * s.y;
        e.z = beta * e.z + one_m * s.z;
        e.w = beta * e.w + one_m * s.w;
        *reinterpret_cast<float4*>(ema + idx) = e;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            ema[i] = beta * ema[i] + one_m * src[i];
        }
    }
}

__global__ void __launch_bounds__(32, 1) v72_accum_opt_gen_stats_kernel(
    float* d_norm_sq8,
    std::uint32_t* d_nonfinite2
) {
    if (threadIdx.x == 0) {
        bool nf = (d_nonfinite2 != nullptr && d_nonfinite2[0] != 0U);
        if (d_norm_sq8 != nullptr) {
            const float step_sq = d_norm_sq8[0];
            if (!isfinite(step_sq)) {
                nf = true;
                if (d_nonfinite2 != nullptr) {
                    d_nonfinite2[0] = 1U;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float s = d_norm_sq8[c];
                    if (isfinite(s) && s > d_norm_sq8[4 + c]) {
                        d_norm_sq8[4 + c] = s;
                    }
                }
            }
        }
        if (d_nonfinite2 != nullptr && nf) {
            d_nonfinite2[1] += 1U;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_scale_grads_kernel(
    float* grads,
    const float* d_norm_sq,
    const std::uint32_t* d_nonfinite,
    float max_norm,
    Sz numel
) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float norm_sq = (d_norm_sq != nullptr) ? d_norm_sq[0] : 0.0F;
    const float norm = sqrtf(fmaxf(norm_sq, 0.0F));
    if ((d_nonfinite != nullptr && *d_nonfinite != 0U) || !isfinite(norm_sq) || !isfinite(norm)) {
        if (idx + 4U <= numel) {
            *reinterpret_cast<float4*>(grads + idx) = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        } else {
            for (Sz i = idx; i < numel; ++i) {
                grads[i] = 0.0F;
            }
        }
        return;
    }
    if (norm <= max_norm || norm <= 1.0e-12F) {
        return;
    }
    const float scale = max_norm / norm;
    if (idx + 4U <= numel) {
        float4 g = *reinterpret_cast<const float4*>(grads + idx);
        g.x *= scale;
        g.y *= scale;
        g.z *= scale;
        g.w *= scale;
        *reinterpret_cast<float4*>(grads + idx) = g;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            grads[i] *= scale;
        }
    }
}

__device__ __forceinline__ float v72_warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float v72_region_b_wd_term(
    float w,
    float u_step,
    float lr,
    float wd,
    bool cautious_wd
) noexcept {
    if (wd <= 0.0F) {
        return 0.0F;
    }
    const float gate = (!cautious_wd || (u_step * w > 0.0F)) ? 1.0F : 0.0F;
    return lr * wd * gate * w;
}

bool is_v73_new_layer_region_b_param(const std::string& name) noexcept {
    return name == "stem.w_ext" || name == "scorer.chi_geom_emb" || name == "scorer.w_cand_feat";
}

bool is_optional_zero_init_load_key(const std::string& name) noexcept {
    return name == "scorer.w_q_rank4" || name == "scorer.b_q_rank4" ||
        name == "scorer.w_q_rank4_opp" || name == "scorer.b_q_rank4_opp" ||
        name == "scorer.w_q_pub_rank4" || name == "scorer.b_q_pub_rank4" || name == "stem.w_ext" ||
        name == "scorer.w_hero_seat" || name == "scorer.chi_geom_emb" ||
        name == "scorer.w_cand_feat" || name == "scorer.w_cand_direct" || name == "cand_target.w" ||
        name == "cand_target.b" || name == "reading.w_opp_seat" || name == "reading.b_opp_seat" ||
        name == "reading.w_tile_dpts" || name == "reading.b_tile_dpts";
}

// Option S3-C: exact 6x suit-symmetry averaging across 3 suit blocks of `block_rows` rows each.
__global__ void __launch_bounds__(256, 4) v72_s3_proj_rows3xN_kernel(
    float* f32,
    Bf16* bf16_opt,
    int row_off,
    int block_rows,
    int stride_cols
) {
    const Sz cols = static_cast<Sz>(stride_cols);
    const Sz total = static_cast<Sz>(block_rows) * cols;
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const Sz r = idx / cols;
    const Sz c = idx - r * cols;
    const Sz br = static_cast<Sz>(block_rows);
    const Sz i0 = (static_cast<Sz>(row_off) + r) * cols + c;
    const Sz i1 = (static_cast<Sz>(row_off) + br + r) * cols + c;
    const Sz i2 = (static_cast<Sz>(row_off) + 2U * br + r) * cols + c;
    const float avg = (f32[i0] + f32[i1] + f32[i2]) * (1.0F / 3.0F);
    f32[i0] = avg;
    f32[i1] = avg;
    f32[i2] = avg;
    if (bf16_opt != nullptr) {
        const Bf16 bavg = __float2bfloat16_rn(avg);
        bf16_opt[i0] = bavg;
        bf16_opt[i1] = bavg;
        bf16_opt[i2] = bavg;
    }
}

// Option S3-C: exact 6x suit-symmetry averaging for belief.b1_bias [4, 37] (cols 0..26 & 34..36).
__global__ void __launch_bounds__(64, 2) v72_s3_proj_b1_bias_kernel(float* f32, Bf16* bf16_opt) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= 40) {
        return;
    }
    const int z = tid / 10;
    const int k = tid - z * 10;
    const Sz row = static_cast<Sz>(z) * 37U;
    Sz i0 = 0U;
    Sz i1 = 0U;
    Sz i2 = 0U;
    if (k < 9) {
        i0 = row + static_cast<Sz>(k);
        i1 = row + static_cast<Sz>(9 + k);
        i2 = row + static_cast<Sz>(18 + k);
    } else {
        i0 = row + 34U;
        i1 = row + 35U;
        i2 = row + 36U;
    }
    const float avg = (f32[i0] + f32[i1] + f32[i2]) * (1.0F / 3.0F);
    f32[i0] = avg;
    f32[i1] = avg;
    f32[i2] = avg;
    if (bf16_opt != nullptr) {
        const Bf16 bavg = __float2bfloat16_rn(avg);
        bf16_opt[i0] = bavg;
        bf16_opt[i1] = bavg;
        bf16_opt[i2] = bavg;
    }
}

void project_s3_equiv_ptrs(
    const V72ParamPtrs<float>& pf,
    const V72ParamPtrs<Bf16>* pb_opt,
    const V72ModelConfig& cfg,
    cudaStream_t stream
) {
    const int W = cfg.width;
    if (pf.pos_emb != nullptr && W > 0) {
        const Sz total = 9U * static_cast<Sz>(W);
        const unsigned int blks = static_cast<unsigned int>((total + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks, 256U, 0U, stream>>>(
            pf.pos_emb,
            (pb_opt != nullptr) ? pb_opt->pos_emb : nullptr,
            0,
            9,
            W
        );
    }
    if (cfg.enable_event_gru && pf.eg_emb_table != nullptr && cfg.event_dim > 0) {
        const int De = cfg.event_dim;
        const Sz tot_suited = 9U * static_cast<Sz>(De);
        const unsigned int blks_s = static_cast<unsigned int>((tot_suited + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks_s, 256U, 0U, stream>>>(
            pf.eg_emb_table,
            (pb_opt != nullptr) ? pb_opt->eg_emb_table : nullptr,
            14,
            9,
            De
        );
        const unsigned int blks_r = static_cast<unsigned int>((static_cast<Sz>(De) + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks_r, 256U, 0U, stream>>>(
            pf.eg_emb_table,
            (pb_opt != nullptr) ? pb_opt->eg_emb_table : nullptr,
            48,
            1,
            De
        );
    }
    if (!cfg.is_priv_qcritic && pf.w_b1_red5 != nullptr && W > 0) {
        const Sz total = static_cast<Sz>(kV72BeliefRank) * static_cast<Sz>(W);
        const unsigned int blks = static_cast<unsigned int>((total + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks, 256U, 0U, stream>>>(
            pf.w_b1_red5,
            (pb_opt != nullptr) ? pb_opt->w_b1_red5 : nullptr,
            0,
            kV72BeliefRank,
            W
        );
    }
    if (!cfg.is_priv_qcritic && pf.b1_bias != nullptr) {
        v72_s3_proj_b1_bias_kernel<<<1U, 64U, 0U, stream>>>(
            pf.b1_bias,
            (pb_opt != nullptr) ? pb_opt->b1_bias : nullptr
        );
    }
    ck(cudaGetLastError(), "v72_project_s3_equiv");
}

struct V72RegionBAdamWArgs {
    float* param_f32 = nullptr;
    Bf16* param_bf16_opt = nullptr;
    float* m_f32 = nullptr;
    float* v_f32 = nullptr;
    const float* grad_f32 = nullptr;
    const float* init_f32_opt = nullptr;
    const std::uint32_t* nonfinite_dev_opt = nullptr;
    const std::uint8_t* live_mask4_opt = nullptr;
    const std::uint8_t* wd_mask4_opt = nullptr;
    const std::uint8_t* v73_mask4_opt = nullptr;
    Sz n4 = 0U;
    Sz dw1_n4_beg = 0U;
    Sz dw1_n4_end = 0U;
    Sz dw2_n4_beg = 0U;
    Sz dw2_n4_end = 0U;
    float lr = 0.0F;
    float dw_lr_mult = 5.0F;
    float v73_lr_mult = 1.0F;
    float beta1 = 0.9F;
    float beta2 = 0.95F;
    float eps = 1.0e-8F;
    float weight_decay = 0.01F;
    float l2_init_wd = 0.0F;
    float bc1_inv = 1.0F;
    float bc2_inv = 1.0F;
    bool cautious_wd = false;
    bool cautious_mask = false;
};

// Region-B fused float4 AdamW matching v8_cautious_adamw_vec4_kernel with a dedicated 5x
// fan-in-matched LR multiplier exclusively on event_gru.dw1_w and event_gru.dw2_w.
__global__ void __launch_bounds__(256, 4) v72_region_b_adamw_vec4_kernel(V72RegionBAdamWArgs a) {
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    const Sz tid =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * static_cast<Sz>(blockDim.x);

    auto* p4 = reinterpret_cast<float4*>(a.param_f32);
    auto* m4 = reinterpret_cast<float4*>(a.m_f32);
    auto* v4 = reinterpret_cast<float4*>(a.v_f32);
    const auto* g4 = reinterpret_cast<const float4*>(a.grad_f32);
    auto* bf2 = (a.param_bf16_opt != nullptr) ? reinterpret_cast<__nv_bfloat162*>(a.param_bf16_opt)
                                              : nullptr;
    const float one_m_b1 = 1.0F - a.beta1;
    const float one_m_b2 = 1.0F - a.beta2;
    const Sz n4_ceil = ((a.n4 + 31U) / 32U) * 32U;

    for (Sz i = tid; i < n4_ceil; i += stride) {
        const bool valid = (i < a.n4);
        const unsigned int lmask = (valid && a.live_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.live_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        const unsigned int wdmask = (valid && a.wd_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.wd_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        float4 w{};
        float u0 = 0.0F;
        float u1 = 0.0F;
        float u2 = 0.0F;
        float u3 = 0.0F;
        unsigned int a_mask = 0U;

        if (valid && lmask != 0U) {
            w = p4[i];
            const float4 m = m4[i];
            const float4 v = v4[i];
            const float4 gr = g4[i];

            const float g0 = ((lmask & 1U) != 0U) ? gr.x : 0.0F;
            const float g1 = ((lmask & 2U) != 0U) ? gr.y : 0.0F;
            const float g2 = ((lmask & 4U) != 0U) ? gr.z : 0.0F;
            const float g3 = ((lmask & 8U) != 0U) ? gr.w : 0.0F;

            const float nm0 = ((lmask & 1U) != 0U) ? (a.beta1 * m.x + one_m_b1 * g0) : m.x;
            const float nm1 = ((lmask & 2U) != 0U) ? (a.beta1 * m.y + one_m_b1 * g1) : m.y;
            const float nm2 = ((lmask & 4U) != 0U) ? (a.beta1 * m.z + one_m_b1 * g2) : m.z;
            const float nm3 = ((lmask & 8U) != 0U) ? (a.beta1 * m.w + one_m_b1 * g3) : m.w;

            const float nv0 = ((lmask & 1U) != 0U) ? (a.beta2 * v.x + one_m_b2 * g0 * g0) : v.x;
            const float nv1 = ((lmask & 2U) != 0U) ? (a.beta2 * v.y + one_m_b2 * g1 * g1) : v.y;
            const float nv2 = ((lmask & 4U) != 0U) ? (a.beta2 * v.z + one_m_b2 * g2 * g2) : v.z;
            const float nv3 = ((lmask & 8U) != 0U) ? (a.beta2 * v.w + one_m_b2 * g3 * g3) : v.w;

            m4[i] = make_float4(nm0, nm1, nm2, nm3);
            v4[i] = make_float4(nv0, nv1, nv2, nv3);

            const float mh0 = nm0 * a.bc1_inv;
            const float mh1 = nm1 * a.bc1_inv;
            const float mh2 = nm2 * a.bc1_inv;
            const float mh3 = nm3 * a.bc1_inv;

            u0 = ((lmask & 1U) != 0U) ? (mh0 / (sqrtf(nv0 * a.bc2_inv) + a.eps)) : 0.0F;
            u1 = ((lmask & 2U) != 0U) ? (mh1 / (sqrtf(nv1 * a.bc2_inv) + a.eps)) : 0.0F;
            u2 = ((lmask & 4U) != 0U) ? (mh2 / (sqrtf(nv2 * a.bc2_inv) + a.eps)) : 0.0F;
            u3 = ((lmask & 8U) != 0U) ? (mh3 / (sqrtf(nv3 * a.bc2_inv) + a.eps)) : 0.0F;

            if (a.cautious_mask) {
                a_mask = ((((lmask & 1U) != 0U) && (mh0 * g0 > 0.0F)) ? 1U : 0U) |
                    ((((lmask & 2U) != 0U) && (mh1 * g1 > 0.0F)) ? 2U : 0U) |
                    ((((lmask & 4U) != 0U) && (mh2 * g2 > 0.0F)) ? 4U : 0U) |
                    ((((lmask & 8U) != 0U) && (mh3 * g3 > 0.0F)) ? 8U : 0U);
            }
        }

        if (a.cautious_mask) {
            a_mask &= lmask;
            const float lane_act = static_cast<float>(__popc(a_mask));
            const float lane_live = static_cast<float>(__popc(lmask));
            const float warp_act = v72_warp_sum_f32(lane_act);
            const float warp_live = v72_warp_sum_f32(lane_live);
            const float phi =
                (warp_live > 0.0F) ? fminf(4.0F, warp_live / fmaxf(warp_act, 1.0F)) : 1.0F;
            u0 = ((a_mask & 1U) != 0U) ? (phi * u0) : 0.0F;
            u1 = ((a_mask & 2U) != 0U) ? (phi * u1) : 0.0F;
            u2 = ((a_mask & 4U) != 0U) ? (phi * u2) : 0.0F;
            u3 = ((a_mask & 8U) != 0U) ? (phi * u3) : 0.0F;
        }

        if (valid && lmask != 0U) {
            const bool is_eg_dw =
                (i >= a.dw1_n4_beg && i < a.dw1_n4_end) || (i >= a.dw2_n4_beg && i < a.dw2_n4_end);
            const unsigned int v73mask = (a.v73_mask4_opt != nullptr)
                ? (static_cast<unsigned int>(a.v73_mask4_opt[i]) & 0xFU)
                : 0U;
            const float base_lr = is_eg_dw ? (a.lr * a.dw_lr_mult) : a.lr;
            const float lr0 = ((v73mask & 1U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr1 = ((v73mask & 2U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr2 = ((v73mask & 4U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr3 = ((v73mask & 8U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float wd0 = ((wdmask & 1U) != 0U) ? a.weight_decay : 0.0F;
            const float wd1 = ((wdmask & 2U) != 0U) ? a.weight_decay : 0.0F;
            const float wd2 = ((wdmask & 4U) != 0U) ? a.weight_decay : 0.0F;
            const float wd3 = ((wdmask & 8U) != 0U) ? a.weight_decay : 0.0F;
            const bool has_l2i = (a.init_f32_opt != nullptr && a.l2_init_wd > 0.0F);
            const float4 wi = has_l2i ? reinterpret_cast<const float4*>(a.init_f32_opt)[i]
                                      : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            const float l2i0 =
                (has_l2i && (wdmask & 1U) != 0U) ? (lr0 * a.l2_init_wd * (w.x - wi.x)) : 0.0F;
            const float l2i1 =
                (has_l2i && (wdmask & 2U) != 0U) ? (lr1 * a.l2_init_wd * (w.y - wi.y)) : 0.0F;
            const float l2i2 =
                (has_l2i && (wdmask & 4U) != 0U) ? (lr2 * a.l2_init_wd * (w.z - wi.z)) : 0.0F;
            const float l2i3 =
                (has_l2i && (wdmask & 8U) != 0U) ? (lr3 * a.l2_init_wd * (w.w - wi.w)) : 0.0F;
            const float nw0 = ((lmask & 1U) != 0U)
                ? (w.x - lr0 * u0 - v72_region_b_wd_term(w.x, u0, lr0, wd0, a.cautious_wd) - l2i0)
                : w.x;
            const float nw1 = ((lmask & 2U) != 0U)
                ? (w.y - lr1 * u1 - v72_region_b_wd_term(w.y, u1, lr1, wd1, a.cautious_wd) - l2i1)
                : w.y;
            const float nw2 = ((lmask & 4U) != 0U)
                ? (w.z - lr2 * u2 - v72_region_b_wd_term(w.z, u2, lr2, wd2, a.cautious_wd) - l2i2)
                : w.z;
            const float nw3 = ((lmask & 8U) != 0U)
                ? (w.w - lr3 * u3 - v72_region_b_wd_term(w.w, u3, lr3, wd3, a.cautious_wd) - l2i3)
                : w.w;

            p4[i] = make_float4(nw0, nw1, nw2, nw3);
            if (bf2 != nullptr) {
                bf2[i * 2U + 0U] = __floats2bfloat162_rn(nw0, nw1);
                bf2[i * 2U + 1U] = __floats2bfloat162_rn(nw2, nw3);
            }
        }
    }
}

struct LayoutBuilder {
    std::vector<V72TensorSlice> slices;
    std::vector<V72MuonMatrixSpec> muon_specs;
    Sz cur = 0U;
    Sz radii_cur = 0U;

    Sz add_muon(
        const std::string& name,
        int rows,
        int cols,
        int num_slices,
        bool col_slices = false,
        bool is_attn_head = false,
        bool is_row_sphere = false,
        int per_head_slices = 0,
        bool is_v73_new_layer = false
    ) {
        cur = align_up(cur, kAlignElems);
        const Sz off = cur;
        const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(cols);
        slices.push_back({name, off, n, {static_cast<Sz>(rows), static_cast<Sz>(cols)}});
        const Sz rad_whole = radii_cur;
        radii_cur += static_cast<Sz>(std::max(1, num_slices));
        Sz rad_ph = rad_whole;
        if (is_attn_head && per_head_slices > 0) {
            rad_ph = radii_cur;
            radii_cur += static_cast<Sz>(per_head_slices);
        }
        muon_specs.push_back(
            {off,
             rows,
             cols,
             num_slices,
             col_slices,
             is_attn_head,
             is_row_sphere,
             is_v73_new_layer,
             rad_whole,
             rad_ph}
        );
        cur += n;
        return off;
    }

    Sz add_adam(const std::string& name, const std::vector<Sz>& shape) {
        cur = align_up(cur, kAlignElems);
        const Sz off = cur;
        Sz n = 1U;
        for (Sz d : shape) {
            n *= d;
        }
        slices.push_back({name, off, n, shape});
        cur += n;
        return off;
    }
};

struct LayoutOffsets {
    // Region A: Muon matrices
    Sz w_qgkv[kV72MaxDepth]{};
    Sz w_o[kV72MaxDepth]{};
    Sz w_gate_up[kV72MaxDepth]{};
    Sz w_down[kV72MaxDepth]{};
    Sz w_tile_prim = 0U;
    Sz w_tile_edit = 0U;
    Sz w_seat = 0U;
    Sz w_glob = 0U;
    Sz w_hero_seat = 0U;
    Sz w_scorer_mid = 0U;
    Sz w_critic_in = 0U;
    Sz w_sb1 = 0U;
    Sz w_sb2 = 0U;

    // Region B: AdamW params
    Sz w_stem = 0U;
    Sz w_stem_ext = 0U;
    Sz pos_emb = 0U;
    Sz gamma_stem = 0U;
    Sz eg_emb_table = 0U, eg_dw1_w = 0U, eg_dw1_b = 0U, eg_dw2_w = 0U, eg_dw2_b = 0U;
    Sz eg_gru_wx = 0U, eg_gru_wh = 0U, eg_gru_bx = 0U, eg_gru_bh = 0U, eg_w_out_proj = 0U;
    Sz gamma_pre_attn[kV72MaxDepth]{};
    Sz gamma_q[kV72MaxDepth]{};
    Sz gamma_k[kV72MaxDepth]{};
    Sz b_graph[kV72MaxDepth]{};
    Sz gamma_pre_ffn[kV72MaxDepth]{};
    Sz attnres_q[kV72MaxAttnResQueries]{};
    Sz loop_emb[kV72MaxRecLoops]{};
    Sz gamma_final = 0U;
    Sz kind_emb = 0U, scal_emb = 0U, null_prim = 0U, null_seat = 0U;
    Sz edit_cnt_emb = 0U, edit_red_emb = 0U;
    Sz chi_geom_emb = 0U, w_cand_feat = 0U, w_cand_direct = 0U;
    Sz b_scorer = 0U, b_scorer_mid = 0U;
    Sz w_scorer_out = 0U, b_scorer_out = 0U;
    Sz w_q_rank4 = 0U, b_q_rank4 = 0U;
    Sz w_q_rank4_opp = 0U, b_q_rank4_opp = 0U;
    Sz w_q_pub_rank4 = 0U, b_q_pub_rank4 = 0U;
    Sz pma_seeds = 0U, b_critic_in = 0U, alpha_sb1 = 0U, alpha_sb2 = 0U;
    Sz w_rank4 = 0U, b_rank4 = 0U, w_hlgauss = 0U, b_hlgauss = 0U;
    Sz w_b1_seat = 0U, w_b1_tile = 0U, w_b1_red5 = 0U, b1_bias = 0U;
    Sz w_b2_wait = 0U, b_b2_wait = 0U, w_b2_danger = 0U, b_b2_danger = 0U;
    Sz w_cand_target = 0U, b_cand_target = 0U;
    Sz w_read_opp = 0U, b_read_opp = 0U, w_read_tile = 0U, b_read_tile = 0U;

    Sz muon_numel = 0U;
    Sz adamw_numel = 0U;
    Sz total_numel = 0U;
};

LayoutOffsets build_layout(const V72ModelConfig& c, bool enable_qboost_4seat, LayoutBuilder& lb) {
    const int eff_d = c.effective_depth();
    if (c.depth <= 0 || c.depth > kV72MaxDepth || eff_d <= 0 || eff_d > kV72MaxDepth ||
        c.width <= 0 || (c.width % 64) != 0 || c.rec_loops < 1 || c.rec_loops > kV72MaxRecLoops) {
        throw std::invalid_argument(
            "V72ModelConfig: invalid depth/effective_depth/width/rec_loops"
        );
    }
    if (c.rec_core_len > 0 &&
        (c.rec_core_start < 0 || c.rec_core_start + c.rec_core_len > c.depth)) {
        throw std::invalid_argument("V72ModelConfig: invalid rec_core_start/rec_core_len");
    }
    LayoutOffsets o{};
    const int W = c.width;
    const int F = c.swiglu_ff;
    const int H = c.heads;
    const int De = c.event_dim;

    // Region A: Muon 2D matrices
    for (int l = 0; l < c.depth; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        o.w_qgkv[l] = lb.add_muon(p + "w_qgkv", 4 * W, W, 4, false, true, false, 4 * H);
        o.w_o[l] = lb.add_muon(p + "w_o", W, W, 1, true, true, false, H);
        o.w_gate_up[l] = lb.add_muon(p + "w_gate_up", 2 * F, W, 2);
        o.w_down[l] = lb.add_muon(p + "w_down", W, F, 1);
    }
    o.w_tile_prim = lb.add_muon("scorer.w_tile_prim", W, W, 1);
    o.w_tile_edit = lb.add_muon("scorer.w_tile_edit", W, W, 1);
    o.w_seat = lb.add_muon("scorer.w_seat", W, W, 1);
    o.w_glob = lb.add_muon("scorer.w_glob", W, W, 1);
    if (c.is_v73_wire()) {
        o.w_hero_seat = lb.add_muon("scorer.w_hero_seat", W, W, 1, false, false, false, 0, true);
    }
    o.w_scorer_mid = lb.add_muon("scorer.w_mid", W, W, 1);
    o.w_critic_in = lb.add_muon("critic.w_in", W, 4 * W, 1);
    o.w_sb1 = lb.add_muon("critic.w_sb1", W, W, 1, false, false, true, 0);
    o.w_sb2 = lb.add_muon("critic.w_sb2", W, W, 1, false, false, true, 0);
    o.muon_numel = align_up(lb.cur, kAlignElems);
    lb.cur = o.muon_numel;

    // Region B: AdamW params (embeddings, stem, GRU, norms, biases, output heads)
    const Sz wu = static_cast<Sz>(W);
    o.w_stem = lb.add_adam("stem.w", {wu, static_cast<Sz>(c.wire_width)});
    if (c.is_v73_wire()) {
        o.w_stem_ext = lb.add_adam("stem.w_ext", {wu, static_cast<Sz>(c.tok_ext_cols())});
    }
    o.pos_emb = lb.add_adam("stem.pos_emb", {39U, wu});
    o.gamma_stem = lb.add_adam("stem.gamma", {wu});

    if (c.enable_event_gru) {
        const Sz deu = static_cast<Sz>(De);
        o.eg_emb_table =
            lb.add_adam("event_gru.emb_table", {static_cast<Sz>(kEventEmbTotalRows), deu});
        o.eg_dw1_w = lb.add_adam("event_gru.dw1_w", {static_cast<Sz>(c.event_conv_k), deu});
        o.eg_dw1_b = lb.add_adam("event_gru.dw1_b", {deu});
        o.eg_dw2_w = lb.add_adam("event_gru.dw2_w", {static_cast<Sz>(c.event_conv_k), deu});
        o.eg_dw2_b = lb.add_adam("event_gru.dw2_b", {deu});
        o.eg_gru_wx = lb.add_adam("event_gru.gru_wx", {deu, 3U * deu});
        o.eg_gru_wh = lb.add_adam("event_gru.gru_wh", {deu, 3U * deu});
        o.eg_gru_bx = lb.add_adam("event_gru.gru_bx", {3U * deu});
        o.eg_gru_bh = lb.add_adam("event_gru.gru_bh", {3U * deu});
        o.eg_w_out_proj = lb.add_adam("event_gru.w_out_proj", {wu, 2U * deu});
    }

    for (int l = 0; l < c.depth; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        o.gamma_pre_attn[l] = lb.add_adam(p + "gamma_pre_attn", {wu});
        o.gamma_q[l] = lb.add_adam(p + "gamma_q", {wu});
        o.gamma_k[l] = lb.add_adam(p + "gamma_k", {wu});
        if (c.enable_graph_bias) {
            o.b_graph[l] = lb.add_adam(
                p + "b_graph",
                {static_cast<Sz>(H), static_cast<Sz>(c.graph_edge_types())}
            );
        }
        o.gamma_pre_ffn[l] = lb.add_adam(p + "gamma_pre_ffn", {wu});
    }
    if (c.enable_attn_res) {
        for (int q = 0; q < 2 * eff_d + 1; ++q) {
            o.attnres_q[q] = lb.add_adam("attnres.q." + std::to_string(q), {wu});
        }
    }
    if (c.rec_core_len > 0 && c.rec_loops > 1) {
        for (int p = 1; p < c.rec_loops; ++p) {
            o.loop_emb[p] = lb.add_adam("rec.loop_emb." + std::to_string(p), {wu});
        }
    }
    o.gamma_final = lb.add_adam("final_norm.gamma", {wu});

    o.kind_emb = lb.add_adam("scorer.kind_emb", {13U, wu});
    o.scal_emb = lb.add_adam("scorer.scal_emb", {14U, wu});
    o.null_prim = lb.add_adam("scorer.null_prim", {wu});
    o.null_seat = lb.add_adam("scorer.null_seat", {wu});
    o.edit_cnt_emb = lb.add_adam("scorer.edit_cnt_emb", {4U, wu});
    o.edit_red_emb = lb.add_adam("scorer.edit_red_emb", {wu});
    if (c.is_v73_wire()) {
        o.chi_geom_emb = lb.add_adam("scorer.chi_geom_emb", {3U, wu});
        o.w_cand_feat =
            lb.add_adam("scorer.w_cand_feat", {wu, static_cast<Sz>(c.cand_feat_cols())});
        if (c.enable_cand_direct && !c.is_priv_qcritic) {
            o.w_cand_direct =
                lb.add_adam("scorer.w_cand_direct", {13U, static_cast<Sz>(c.cand_feat_cols())});
        }
    }
    o.b_scorer = lb.add_adam("scorer.b", {wu});
    o.b_scorer_mid = lb.add_adam("scorer.b_mid", {wu});
    o.w_scorer_out = lb.add_adam("scorer.w_out", {wu});
    o.b_scorer_out = lb.add_adam("scorer.b_out", {1U});
    if (c.is_priv_qcritic && c.enable_dist_q_rank4) {
        o.w_q_rank4 = lb.add_adam("scorer.w_q_rank4", {4U, wu});
        o.b_q_rank4 = lb.add_adam("scorer.b_q_rank4", {4U});
        if (enable_qboost_4seat) {
            o.w_q_rank4_opp = lb.add_adam("scorer.w_q_rank4_opp", {12U, wu});
            o.b_q_rank4_opp = lb.add_adam("scorer.b_q_rank4_opp", {12U});
        }
    }
    if (!c.is_priv_qcritic && c.enable_actor_q_pub_rank4) {
        o.w_q_pub_rank4 = lb.add_adam("scorer.w_q_pub_rank4", {4U, wu});
        o.b_q_pub_rank4 = lb.add_adam("scorer.b_q_pub_rank4", {4U});
    }

    o.pma_seeds = lb.add_adam("critic.pma_seeds", {4U, wu});
    o.b_critic_in = lb.add_adam("critic.b_in", {wu});
    o.alpha_sb1 = lb.add_adam("critic.alpha_sb1", {1U});
    o.alpha_sb2 = lb.add_adam("critic.alpha_sb2", {1U});
    o.w_rank4 = lb.add_adam("critic.w_rank4", {16U, wu});
    o.b_rank4 = lb.add_adam("critic.b_rank4", {16U});
    o.w_hlgauss = lb.add_adam("critic.w_hlgauss", {static_cast<Sz>(c.hl_gauss_bins), wu});
    o.b_hlgauss = lb.add_adam("critic.b_hlgauss", {static_cast<Sz>(c.hl_gauss_bins)});

    if (!c.is_priv_qcritic) {
        o.w_b1_seat = lb.add_adam("belief.w_b1_seat", {static_cast<Sz>(kV72BeliefRank), wu});
        o.w_b1_tile = lb.add_adam("belief.w_b1_tile", {static_cast<Sz>(kV72BeliefRank), wu});
        o.w_b1_red5 = lb.add_adam("belief.w_b1_red5", {3U * static_cast<Sz>(kV72BeliefRank), wu});
        o.b1_bias = lb.add_adam("belief.b1_bias", {4U, 37U});
        o.w_b2_wait = lb.add_adam("belief.w_b2_wait", {3U, wu});
        o.b_b2_wait = lb.add_adam("belief.b_b2_wait", {3U});
        o.w_b2_danger = lb.add_adam("belief.w_b2_danger", {3U, wu});
        o.b_b2_danger = lb.add_adam("belief.b_b2_danger", {3U});
        if (c.enable_reading_heads) {
            o.w_read_opp =
                lb.add_adam("reading.w_opp_seat", {static_cast<Sz>(kV73ReadingOppDim), wu});
            o.b_read_opp = lb.add_adam("reading.b_opp_seat", {static_cast<Sz>(kV73ReadingOppDim)});
            o.w_read_tile =
                lb.add_adam("reading.w_tile_dpts", {static_cast<Sz>(kV73ReadingTileDim), wu});
            o.b_read_tile =
                lb.add_adam("reading.b_tile_dpts", {static_cast<Sz>(kV73ReadingTileDim)});
        }
        if (c.enable_cand_target) {
            o.w_cand_target =
                lb.add_adam("cand_target.w", {static_cast<Sz>(kV73CandTargetDim), wu});
            o.b_cand_target = lb.add_adam("cand_target.b", {static_cast<Sz>(kV73CandTargetDim)});
        }
    }

    o.total_numel = align_up(lb.cur, kAlignElems);
    o.adamw_numel = o.total_numel - o.muon_numel;
    return o;
}

template <typename T>
V72ParamPtrs<T> bind_ptrs(
    T* base,
    const V72ModelConfig& c,
    bool enable_qboost_4seat,
    const LayoutOffsets& o
) {
    V72ParamPtrs<T> p{};
    if (base == nullptr) {
        return p;
    }
    p.w_stem = base + o.w_stem;
    p.w_stem_ext = c.is_v73_wire() ? (base + o.w_stem_ext) : nullptr;
    p.pos_emb = base + o.pos_emb;
    p.gamma_stem = base + o.gamma_stem;
    if (c.enable_event_gru) {
        p.eg_emb_table = base + o.eg_emb_table;
        p.eg_dw1_w = base + o.eg_dw1_w;
        p.eg_dw1_b = base + o.eg_dw1_b;
        p.eg_dw2_w = base + o.eg_dw2_w;
        p.eg_dw2_b = base + o.eg_dw2_b;
        p.eg_gru_wx = base + o.eg_gru_wx;
        p.eg_gru_wh = base + o.eg_gru_wh;
        p.eg_gru_bx = base + o.eg_gru_bx;
        p.eg_gru_bh = base + o.eg_gru_bh;
        p.eg_w_out_proj = base + o.eg_w_out_proj;
    }
    for (int l = 0; l < c.depth; ++l) {
        p.layers[l].gamma_pre_attn = base + o.gamma_pre_attn[l];
        p.layers[l].w_qgkv = base + o.w_qgkv[l];
        p.layers[l].gamma_q = base + o.gamma_q[l];
        p.layers[l].gamma_k = base + o.gamma_k[l];
        p.layers[l].b_graph = c.enable_graph_bias ? (base + o.b_graph[l]) : nullptr;
        p.layers[l].w_o = base + o.w_o[l];
        p.layers[l].gamma_pre_ffn = base + o.gamma_pre_ffn[l];
        p.layers[l].w_gate_up = base + o.w_gate_up[l];
        p.layers[l].w_down = base + o.w_down[l];
    }
    if (c.enable_attn_res) {
        const int eff_d = c.effective_depth();
        for (int q = 0; q < 2 * eff_d + 1; ++q) {
            p.attnres_q[q] = base + o.attnres_q[q];
        }
    }
    if (c.rec_core_len > 0 && c.rec_loops > 1) {
        for (int lp_i = 1; lp_i < c.rec_loops; ++lp_i) {
            p.loop_emb[lp_i] = base + o.loop_emb[lp_i];
        }
    }
    p.gamma_final = base + o.gamma_final;
    p.w_tile_prim = base + o.w_tile_prim;
    p.w_tile_edit = base + o.w_tile_edit;
    p.w_seat = base + o.w_seat;
    p.w_glob = base + o.w_glob;
    p.w_hero_seat = c.is_v73_wire() ? (base + o.w_hero_seat) : nullptr;
    p.kind_emb = base + o.kind_emb;
    p.scal_emb = base + o.scal_emb;
    p.null_prim = base + o.null_prim;
    p.null_seat = base + o.null_seat;
    p.edit_cnt_emb = base + o.edit_cnt_emb;
    p.edit_red_emb = base + o.edit_red_emb;
    if (c.is_v73_wire()) {
        p.chi_geom_emb = base + o.chi_geom_emb;
        p.w_cand_feat = base + o.w_cand_feat;
        if (c.enable_cand_direct && !c.is_priv_qcritic) {
            p.w_cand_direct = base + o.w_cand_direct;
        }
    }
    p.b_scorer = base + o.b_scorer;
    p.w_scorer_mid = base + o.w_scorer_mid;
    p.b_scorer_mid = base + o.b_scorer_mid;
    p.w_scorer_out = base + o.w_scorer_out;
    p.b_scorer_out = base + o.b_scorer_out;
    if (c.is_priv_qcritic && c.enable_dist_q_rank4) {
        p.w_q_rank4 = base + o.w_q_rank4;
        p.b_q_rank4 = base + o.b_q_rank4;
        if (enable_qboost_4seat) {
            p.w_q_rank4_opp = base + o.w_q_rank4_opp;
            p.b_q_rank4_opp = base + o.b_q_rank4_opp;
        }
    }
    if (!c.is_priv_qcritic && c.enable_actor_q_pub_rank4) {
        p.w_q_pub_rank4 = base + o.w_q_pub_rank4;
        p.b_q_pub_rank4 = base + o.b_q_pub_rank4;
    }
    p.pma_seeds = base + o.pma_seeds;
    p.w_critic_in = base + o.w_critic_in;
    p.b_critic_in = base + o.b_critic_in;
    p.w_sb1 = base + o.w_sb1;
    p.alpha_sb1 = base + o.alpha_sb1;
    p.w_sb2 = base + o.w_sb2;
    p.alpha_sb2 = base + o.alpha_sb2;
    p.w_rank4 = base + o.w_rank4;
    p.b_rank4 = base + o.b_rank4;
    p.w_hlgauss = base + o.w_hlgauss;
    p.b_hlgauss = base + o.b_hlgauss;
    if (!c.is_priv_qcritic) {
        p.w_b1_seat = base + o.w_b1_seat;
        p.w_b1_tile = base + o.w_b1_tile;
        p.w_b1_red5 = base + o.w_b1_red5;
        p.b1_bias = base + o.b1_bias;
        p.w_b2_wait = base + o.w_b2_wait;
        p.b_b2_wait = base + o.b_b2_wait;
        p.w_b2_danger = base + o.w_b2_danger;
        p.b_b2_danger = base + o.b_b2_danger;
        if (c.enable_reading_heads) {
            p.w_read_opp = base + o.w_read_opp;
            p.b_read_opp = base + o.b_read_opp;
            p.w_read_tile = base + o.w_read_tile;
            p.b_read_tile = base + o.b_read_tile;
        }
        if (c.enable_cand_target) {
            p.w_cand_target = base + o.w_cand_target;
            p.b_cand_target = base + o.b_cand_target;
        }
    }
    return p;
}

}  // namespace

V72ModelParams::~V72ModelParams() {
    free_all();
}

V72ModelParams::V72ModelParams(V72ModelParams&& o) noexcept {
    *this = std::move(o);
}

V72ModelParams& V72ModelParams::operator=(V72ModelParams&& o) noexcept {
    if (this == &o) {
        return *this;
    }
    free_all();
    cfg = o.cfg;
    enable_qboost_4seat = std::exchange(o.enable_qboost_4seat, false);
    muon_numel = std::exchange(o.muon_numel, 0U);
    adamw_numel = std::exchange(o.adamw_numel, 0U);
    total_numel = std::exchange(o.total_numel, 0U);
    master_f32 = std::exchange(o.master_f32, nullptr);
    weight_bf16 = std::exchange(o.weight_bf16, nullptr);
    grad_f32 = std::exchange(o.grad_f32, nullptr);
    ema_f32 = std::exchange(o.ema_f32, nullptr);
    init_f32 = std::exchange(o.init_f32, nullptr);
    adam_live_lane_mask4 = std::exchange(o.adam_live_lane_mask4, nullptr);
    adam_wd_lane_mask4 = std::exchange(o.adam_wd_lane_mask4, nullptr);
    adam_v73_lane_mask4 = std::exchange(o.adam_v73_lane_mask4, nullptr);
    hyperball_radii_f32 = std::exchange(o.hyperball_radii_f32, nullptr);
    hyperball_radii_count = std::exchange(o.hyperball_radii_count, 0U);
    f32 = std::exchange(o.f32, {});
    bf16 = std::exchange(o.bf16, {});
    grad = std::exchange(o.grad, {});
    ema = std::exchange(o.ema, {});
    slices = std::move(o.slices);
    muon_specs = std::move(o.muon_specs);
    return *this;
}

void V72ModelParams::free_all() noexcept {
    if (master_f32 != nullptr)
        (void)cudaFree(master_f32);
    if (weight_bf16 != nullptr)
        (void)cudaFree(weight_bf16);
    if (grad_f32 != nullptr)
        (void)cudaFree(grad_f32);
    if (ema_f32 != nullptr)
        (void)cudaFree(ema_f32);
    if (init_f32 != nullptr)
        (void)cudaFree(init_f32);
    if (adam_live_lane_mask4 != nullptr)
        (void)cudaFree(adam_live_lane_mask4);
    if (adam_wd_lane_mask4 != nullptr)
        (void)cudaFree(adam_wd_lane_mask4);
    if (adam_v73_lane_mask4 != nullptr)
        (void)cudaFree(adam_v73_lane_mask4);
    if (hyperball_radii_f32 != nullptr)
        (void)cudaFree(hyperball_radii_f32);
    master_f32 = nullptr;
    weight_bf16 = nullptr;
    grad_f32 = nullptr;
    ema_f32 = nullptr;
    init_f32 = nullptr;
    adam_live_lane_mask4 = nullptr;
    adam_wd_lane_mask4 = nullptr;
    adam_v73_lane_mask4 = nullptr;
    hyperball_radii_f32 = nullptr;
    hyperball_radii_count = 0U;
    f32 = {};
    bf16 = {};
    grad = {};
    ema = {};
    slices.clear();
    muon_specs.clear();
    enable_qboost_4seat = false;
    total_numel = muon_numel = adamw_numel = 0U;
}

void V72ModelParams::allocate_and_init(
    const V72ModelConfig& config,
    std::uint64_t seed,
    bool init_ema,
    bool enable_qboost_4seat_opt
) {
    free_all();
    cfg = config;
    enable_qboost_4seat = enable_qboost_4seat_opt && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4;
    LayoutBuilder lb{};
    const LayoutOffsets o = build_layout(cfg, enable_qboost_4seat, lb);
    muon_numel = o.muon_numel;
    adamw_numel = o.adamw_numel;
    total_numel = o.total_numel;
    slices = std::move(lb.slices);
    muon_specs = std::move(lb.muon_specs);
    hyperball_radii_count = lb.radii_cur;

    ck(cudaMalloc(&master_f32, total_numel * sizeof(float)), "v72 malloc master_f32");
    ck(cudaMalloc(&weight_bf16, total_numel * sizeof(Bf16)), "v72 malloc weight_bf16");
    ck(cudaMalloc(&grad_f32, total_numel * sizeof(float)), "v72 malloc grad_f32");
    ck(cudaMemset(grad_f32, 0, total_numel * sizeof(float)), "v72 zero grad");
    if (init_ema) {
        ck(cudaMalloc(&ema_f32, total_numel * sizeof(float)), "v72 malloc ema_f32");
    }
    if (adamw_numel > 0U) {
        const Sz adam_n4 = adamw_numel / 4U;
        std::vector<std::uint8_t> h_live(adam_n4, 0U);
        std::vector<std::uint8_t> h_wd(adam_n4, 0U);
        std::vector<std::uint8_t> h_v73(adam_n4, 0U);
        for (const auto& sl : slices) {
            if (sl.offset < muon_numel) {
                continue;
            }
            const bool allow_wd = !is_no_wd_region_b_param(sl);
            const bool is_v73 = is_v73_new_layer_region_b_param(sl.name);
            const Sz rel0 = sl.offset - muon_numel;
            for (Sz k = 0U; k < sl.numel; ++k) {
                const Sz idx = rel0 + k;
                const Sz q = idx >> 2U;
                const unsigned int lane = static_cast<unsigned int>(idx & 3U);
                if (q < adam_n4) {
                    const auto bit = static_cast<std::uint8_t>(1U << lane);
                    h_live[q] |= bit;
                    if (allow_wd) {
                        h_wd[q] |= bit;
                    }
                    if (is_v73) {
                        h_v73[q] |= bit;
                    }
                }
            }
        }
        ck(cudaMalloc(&adam_live_lane_mask4, adam_n4), "v72 malloc adam_live_lane_mask4");
        ck(cudaMalloc(&adam_wd_lane_mask4, adam_n4), "v72 malloc adam_wd_lane_mask4");
        ck(cudaMalloc(&adam_v73_lane_mask4, adam_n4), "v72 malloc adam_v73_lane_mask4");
        ck(cudaMemcpy(adam_live_lane_mask4, h_live.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_live_lane_mask4");
        ck(cudaMemcpy(adam_wd_lane_mask4, h_wd.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_wd_lane_mask4");
        ck(cudaMemcpy(adam_v73_lane_mask4, h_v73.data(), adam_n4, cudaMemcpyHostToDevice),
           "v72 upload adam_v73_lane_mask4");
    }
    if (hyperball_radii_count > 0U) {
        ck(cudaMalloc(&hyperball_radii_f32, hyperball_radii_count * sizeof(float)),
           "v72 malloc hyperball_radii_f32");
    }

    std::vector<float> h(total_numel, 0.0F);
    std::mt19937_64 rng(seed);
    auto fill_norm = [&](Sz off, Sz n, float stddev) {
        std::normal_distribution<float> nd(0.0F, stddev);
        for (Sz i = 0U; i < n; ++i) {
            h[off + i] = nd(rng);
        }
    };
    auto fill_const = [&](Sz off, Sz n, float val) {
        std::fill(
            h.begin() + static_cast<std::ptrdiff_t>(off),
            h.begin() + static_cast<std::ptrdiff_t>(off + n),
            val
        );
    };

    auto is_zero_init_param = [](const std::string& name) -> bool {
        if (name.find("b_graph") != std::string::npos ||
            name.find("attnres.q.") != std::string::npos ||
            name.find("rec.loop_emb.") != std::string::npos || name == "belief.b1_bias" ||
            name == "belief.b_b2_wait" || name == "belief.b_b2_danger" ||
            name == "event_gru.dw1_b" || name == "event_gru.dw2_b" || name == "event_gru.gru_bx" ||
            name == "event_gru.gru_bh" || name == "stem.w_ext" || name == "scorer.w_hero_seat" ||
            name == "scorer.chi_geom_emb" || name == "scorer.w_cand_feat" ||
            name == "scorer.w_cand_direct" || name == "scorer.w_q_pub_rank4" ||
            name == "scorer.b_q_pub_rank4" || name == "cand_target.w" || name == "cand_target.b" ||
            name == "reading.w_opp_seat" || name == "reading.b_opp_seat" ||
            name == "reading.w_tile_dpts" || name == "reading.b_tile_dpts") {
            return true;
        }
        // Match explicit bias names whose suffix after '.' starts with 'b' (e.g. scorer.b,
        // scorer.b_mid, scorer.b_out, critic.b_in, critic.b_rank4, critic.b_hlgauss),
        // NEVER weight matrices like belief.w_b1_seat / belief.w_b2_wait!
        const Sz dot = name.rfind('.');
        if (dot != std::string::npos && dot + 1U < name.size()) {
            const std::string leaf = name.substr(dot + 1U);
            return (leaf == "b" || leaf.rfind("b_", 0U) == 0U);
        }
        return false;
    };

    const float res_scale = 1.0F / std::sqrt(2.0F * static_cast<float>(cfg.effective_depth()));
    for (const auto& s : slices) {
        if (s.name.find("gamma") != std::string::npos) {
            fill_const(s.offset, s.numel, 1.0F);
        } else if (s.name.find("alpha_sb") != std::string::npos) {
            fill_const(s.offset, s.numel, 0.1F);
        } else if (is_zero_init_param(s.name)) {
            // Zero-init per Block AttnRes / Graph-bias / bias specs (never 2D belief weights!)
        } else if (
            cfg.is_priv_qcritic &&
            (s.name == "scorer.w_out" || s.name == "scorer.w_q_rank4" ||
             s.name == "scorer.w_q_rank4_opp")
        ) {
            // Zero-init privileged Q-head output vector / distributional 4-rank head per v7.2 spec
        } else if (s.name == "event_gru.dw1_w" || s.name == "event_gru.dw2_w") {
            // Causal-Dirac init: N(0, 0.08) across k = 0..K-1 plus +sqrt(2) on newest causal tap
            // k = K - 1 (k = 4 for K = 5), preventing SiLU attenuation and AdamW freeze.
            fill_norm(s.offset, s.numel, 0.08F);
            if (s.shape.size() == 2U && s.shape[0] > 0U && s.shape[1] > 0U) {
                constexpr float kSqrt2 = 1.4142135623730950488F;
                const Sz tap_off = s.offset + (s.shape[0] - 1U) * s.shape[1];
                for (Sz c = 0U; c < s.shape[1]; ++c) {
                    h[tap_off + c] += kSqrt2;
                }
            }
        } else if (s.name == "event_gru.gru_wx" || s.name == "event_gru.gru_wh") {
            // GRU weights are stored [D_e, 3*D_e] (row-major fan_in x fan_out): use fan_in=D_e.
            const float fan_in = static_cast<float>(std::max<Sz>(1U, s.shape[0]));
            fill_norm(s.offset, s.numel, 1.0F / std::sqrt(fan_in));
        } else if (s.name == "scorer.w_out") {
            // Near-uniform PPO small output-head init (std = 0.02F, matching TPU safetensors_io.py).
            fill_norm(s.offset, s.numel, 0.02F);
        } else if (s.shape.size() == 2U) {
            const float fan_in = static_cast<float>(s.shape[1]);
            float sd = 1.0F / std::sqrt(fan_in);
            if (s.name.find("w_o") != std::string::npos ||
                s.name.find("w_down") != std::string::npos ||
                s.name.find("w_out_proj") != std::string::npos) {
                sd *= res_scale;
            } else if (s.name.find("w_tile_edit") != std::string::npos) {
                sd *= 0.25F;
            }
            fill_norm(s.offset, s.numel, sd);
            if (s.name == "critic.w_sb1" || s.name == "critic.w_sb2") {
                const Sz rows = s.shape[0];
                const Sz cols = s.shape[1];
                for (Sz r = 0U; r < rows; ++r) {
                    float* row_p = h.data() + s.offset + r * cols;
                    double sq = 0.0;
                    for (Sz c = 0U; c < cols; ++c) {
                        const double v = static_cast<double>(row_p[c]);
                        sq += v * v;
                    }
                    const auto inv_n = static_cast<float>(1.0 / std::sqrt(sq + 1.0e-12));
                    for (Sz c = 0U; c < cols; ++c) {
                        row_p[c] *= inv_n;
                    }
                }
            }
        } else {
            fill_norm(s.offset, s.numel, 0.02F);
        }
    }

    ck(cudaMemcpy(master_f32, h.data(), total_numel * sizeof(float), cudaMemcpyHostToDevice),
       "v72 upload master_f32");

    f32 = bind_ptrs(master_f32, cfg, enable_qboost_4seat, o);
    bf16 = bind_ptrs(weight_bf16, cfg, enable_qboost_4seat, o);
    grad = bind_ptrs(grad_f32, cfg, enable_qboost_4seat, o);
    ema = bind_ptrs(ema_f32, cfg, enable_qboost_4seat, o);
    if (ema_f32 != nullptr) {
        ck(cudaMemcpy(ema_f32, master_f32, total_numel * sizeof(float), cudaMemcpyDeviceToDevice),
           "v72 init ema");
    }
    if (cfg.enable_s3_equiv) {
        v72_project_s3_equiv(*this, nullptr);
    }
    refresh_hyperball_radii(nullptr);
    sync_bf16_from_f32(nullptr);
    ck(cudaDeviceSynchronize(), "v72 sync init");
}

void V72ModelParams::snapshot_init_f32(cudaStream_t stream) {
    if (master_f32 == nullptr || total_numel == 0U) {
        return;
    }
    if (init_f32 == nullptr) {
        ck(cudaMalloc(&init_f32, total_numel * sizeof(float)), "v72 malloc init_f32");
    }
    ck(cudaMemcpyAsync(
           init_f32,
           master_f32,
           total_numel * sizeof(float),
           cudaMemcpyDeviceToDevice,
           stream
       ),
       "v72 snapshot init_f32");
}

void v72_project_s3_equiv(V72ModelParams& params, cudaStream_t stream) {
    if (params.master_f32 == nullptr) {
        return;
    }
    project_s3_equiv_ptrs(
        params.f32,
        (params.weight_bf16 != nullptr) ? &params.bf16 : nullptr,
        params.cfg,
        stream
    );
    if (params.ema_f32 != nullptr) {
        project_s3_equiv_ptrs(params.ema, nullptr, params.cfg, stream);
    }
}

void v72_project_s3_equiv_flat(
    const V72ModelParams& ref_params,
    float* flat_f32,
    cudaStream_t stream
) {
    if (ref_params.master_f32 == nullptr || flat_f32 == nullptr) {
        return;
    }
    const float* base = ref_params.master_f32;
    auto remap = [base, flat_f32](const float* p) noexcept -> float* {
        return (p != nullptr) ? (flat_f32 + (p - base)) : nullptr;
    };
    V72ParamPtrs<float> pf{};
    pf.pos_emb = remap(ref_params.f32.pos_emb);
    pf.eg_emb_table = remap(ref_params.f32.eg_emb_table);
    pf.w_b1_red5 = remap(ref_params.f32.w_b1_red5);
    pf.b1_bias = remap(ref_params.f32.b1_bias);
    project_s3_equiv_ptrs(pf, nullptr, ref_params.cfg, stream);
}

void V72ModelParams::refresh_hyperball_radii(cudaStream_t stream) const {
    if (hyperball_radii_f32 == nullptr || master_f32 == nullptr || hyperball_radii_count == 0U) {
        return;
    }
    const int H = cfg.heads;
    for (const auto& sp : muon_specs) {
        const int sr_w = sp.rows / sp.num_slices;
        const SliceRadiusArgs ra_whole{
            master_f32 + sp.offset,
            hyperball_radii_f32 + sp.radius_off_whole,
            sr_w,
            sp.cols,
            sp.cols,
            sp.num_slices,
            false
        };
        v72_compute_slice_frob_radii_kernel<<<
            static_cast<unsigned int>(sp.num_slices),
            256U,
            0U,
            stream>>>(ra_whole);
        if (sp.is_attn_head && sp.radius_off_perhead != sp.radius_off_whole && H > 0) {
            const int ph_slices = sp.col_slices ? H : (4 * H);
            const int ph_rows = sp.col_slices ? sp.rows : (sp.rows / ph_slices);
            const int ph_cols = sp.col_slices ? (sp.cols / ph_slices) : sp.cols;
            const SliceRadiusArgs ra_ph{
                master_f32 + sp.offset,
                hyperball_radii_f32 + sp.radius_off_perhead,
                ph_rows,
                ph_cols,
                sp.cols,
                ph_slices,
                sp.col_slices
            };
            v72_compute_slice_frob_radii_kernel<<<
                static_cast<unsigned int>(ph_slices),
                256U,
                0U,
                stream>>>(ra_ph);
        }
    }
}

void V72ModelParams::zero_grad(cudaStream_t stream) const {
    if (grad_f32 != nullptr && total_numel > 0U) {
        ck(cudaMemsetAsync(grad_f32, 0, total_numel * sizeof(float), stream), "v72 zero_grad");
    }
}

void V72ModelParams::sync_bf16_from_f32(cudaStream_t stream) const {
    if (master_f32 != nullptr && weight_bf16 != nullptr) {
        launch_v72_f32_to_bf16(master_f32, weight_bf16, total_numel, stream);
    }
}

void V72ModelParams::sync_bf16_from_ema(cudaStream_t stream) const {
    if (ema_f32 != nullptr && weight_bf16 != nullptr) {
        launch_v72_f32_to_bf16(ema_f32, weight_bf16, total_numel, stream);
    }
}

void V72ModelParams::update_ema(float beta, cudaStream_t stream) const {
    if (ema_f32 == nullptr || master_f32 == nullptr || total_numel == 0U) {
        return;
    }
    const Sz vecs = (total_numel + 3U) / 4U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_ema_update_kernel<<<blocks, 256U, 0U, stream>>>(ema_f32, master_f32, beta, total_numel);
}

namespace {

void save_flat_safetensors_dev(
    const V72ModelConfig& cfg,
    const std::vector<V72TensorSlice>& slices,
    Sz total_numel,
    const float* src_dev,
    const std::string& path,
    const std::map<std::string, std::string>* metadata
) {
    std::vector<float> h(total_numel);
    ck(cudaMemcpy(h.data(), src_dev, total_numel * sizeof(float), cudaMemcpyDeviceToHost),
       "v72 save_safetensors download");
    for (const auto& s : slices) {
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "v72 save_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k)
                );
            }
        }
    }

    std::map<std::string, std::string> merged_meta;
    if (metadata != nullptr) {
        merged_meta = *metadata;
    }
    const bool is_v6_or_v7_wire = (!cfg.is_priv_qcritic && cfg.wire_width == kV72PublicWireWidth) ||
        (cfg.is_priv_qcritic && cfg.wire_width == kV72PrivWireWidth);
    if (is_v6_or_v7_wire) {
        merged_meta.try_emplace("wire_version", std::to_string(cfg.wire_version));
        merged_meta.try_emplace("wire_features_v2", "true");
    }

    std::ostringstream hdr;
    hdr << "{";
    bool first_entry = true;
    if (!merged_meta.empty()) {
        hdr << "\"__metadata__\":{";
        bool first_meta = true;
        for (const auto& [k, v] : merged_meta) {
            if (!first_meta) {
                hdr << ",";
            }
            first_meta = false;
            hdr << "\"" << json_escape_str(k) << "\":\"" << json_escape_str(v) << "\"";
        }
        hdr << "}";
        first_entry = false;
    }
    Sz byte_off = 0U;
    for (Sz i = 0U; i < slices.size(); ++i) {
        const auto& s = slices[i];
        const Sz nbytes = s.numel * sizeof(float);
        if (!first_entry) {
            hdr << ",";
        }
        first_entry = false;
        hdr << "\"" << s.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (Sz j = 0U; j < s.shape.size(); ++j) {
            if (j > 0U)
                hdr << ",";
            hdr << s.shape[j];
        }
        hdr << "],\"data_offsets\":[" << byte_off << "," << (byte_off + nbytes) << "]}";
        byte_off += nbytes;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8U) != 0U) {
        hstr.push_back(' ');
    }
    const std::uint64_t hlen = static_cast<std::uint64_t>(hstr.size());

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    PosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 save_safetensors: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    try {
        posix_write_all(guard.fd, &hlen, 8U, tmp_path);
        posix_write_all(guard.fd, hstr.data(), hstr.size(), tmp_path);
        for (const auto& s : slices) {
            posix_write_all(guard.fd, h.data() + s.offset, s.numel * sizeof(float), tmp_path);
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 save_safetensors: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 save_safetensors: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 save_safetensors: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            (void)::close(guard.fd);
            guard.fd = -1;
        }
        (void)::unlink(tmp_path.c_str());
        throw;
    }
}

void load_flat_safetensors_dev(
    const V72ModelConfig& cfg,
    const std::vector<V72TensorSlice>& slices,
    Sz total_numel,
    const std::string& path,
    float* dst_dev,
    bool apply_metadata
) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("v72 load_safetensors: cannot open " + path);
    }
    std::uint64_t hlen = 0ULL;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in.good() || hlen == 0ULL || hlen > (64ULL << 20U)) {
        throw std::runtime_error("v72 load_safetensors: invalid header length");
    }
    std::string hstr(static_cast<Sz>(hlen), '\0');
    in.read(hstr.data(), static_cast<std::streamsize>(hlen));
    if (!in.good()) {
        throw std::runtime_error("v72 load_safetensors: truncated header in " + path);
    }
    std::unordered_map<std::string, std::string> meta;
    const auto entries = parse_safetensors_header(hstr, &meta);
    if (apply_metadata) {
        const auto mit = meta.find("privq_factorization_a");
        if (mit != meta.end()) {
            std::string v = mit->second;
            for (char& ch : v) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            if (v == "1" || v == "true") {
                apply_metadata_privq_fact_a(const_cast<V72ModelConfig&>(cfg), true);
            } else if (v == "0" || v == "false") {
                apply_metadata_privq_fact_a(const_cast<V72ModelConfig&>(cfg), false);
            }
        }
    }
    const std::streamoff data_base = static_cast<std::streamoff>(8ULL + hlen);
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    const Sz payload_bytes = (file_end >= data_base) ? static_cast<Sz>(file_end - data_base) : 0U;

    std::vector<float> h(total_numel, 0.0F);
    ck(cudaMemcpy(h.data(), dst_dev, total_numel * sizeof(float), cudaMemcpyDeviceToHost),
       "v72 load_safetensors pre-read");

    auto verify_finite_slice = [&](const V72TensorSlice& s) {
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "v72 load_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k) + " in " + path
                );
            }
        }
    };

    for (const auto& s : slices) {
        const auto it = entries.find(s.name);
        if (it == entries.end()) {
            if (is_optional_zero_init_load_key(s.name)) {
                std::fill(
                    h.begin() + static_cast<std::ptrdiff_t>(s.offset),
                    h.begin() + static_cast<std::ptrdiff_t>(s.offset + s.numel),
                    0.0F
                );
                continue;
            }
            throw std::runtime_error("v72 load_safetensors: missing tensor " + s.name);
        }
        const auto& ent = it->second;
        if (!ent.has_dtype || !ent.has_shape || !ent.has_offsets) {
            throw std::runtime_error("v72 load_safetensors: malformed entry " + s.name);
        }
        if (ent.dtype != "F32") {
            throw std::runtime_error(
                "v72 load_safetensors: dtype mismatch on " + s.name + " (expected F32, got " +
                ent.dtype + ")"
            );
        }
        if (ent.shape != s.shape) {
            const bool ckpt_is_actor = (entries.find("belief.w_b1_seat") != entries.end());
            const bool is_stem2d =
                (s.name == "stem.w" && s.shape.size() == 2U && ent.shape.size() == 2U &&
                 ent.shape[0] == s.shape[0]);
            const bool is_leg_pub_v4 = is_stem2d && !cfg.is_priv_qcritic && ent.shape[1] == 96U &&
                (s.shape[1] == 112U || s.shape[1] == 128U);
            const bool is_leg_pub_v5 =
                is_stem2d && !cfg.is_priv_qcritic && ent.shape[1] == 112U && s.shape[1] == 128U;
            const bool is_leg_priv_v4 = is_stem2d && cfg.is_priv_qcritic && !ckpt_is_actor &&
                ent.shape[1] == 104U && (s.shape[1] == 128U || s.shape[1] == 144U);
            const bool is_leg_priv_v5 = is_stem2d && cfg.is_priv_qcritic && !ckpt_is_actor &&
                ent.shape[1] == 128U && s.shape[1] == 144U;
            if (!is_leg_pub_v4 && !is_leg_pub_v5 && !is_leg_priv_v4 && !is_leg_priv_v5) {
                throw std::runtime_error(
                    "v72 load_safetensors: shape mismatch on " + s.name + " (expected " +
                    format_shape(s.shape) + ", got " + format_shape(ent.shape) + ")"
                );
            }
            const Sz rows = s.shape[0];
            const Sz src_cols = ent.shape[1];
            const Sz dst_cols = s.shape[1];
            const Sz src_numel = rows * src_cols;
            if (ent.b1 < ent.b0 || (ent.b1 - ent.b0) != src_numel * sizeof(float) ||
                ent.b1 > payload_bytes) {
                throw std::runtime_error("v72 load_safetensors: size mismatch on " + s.name);
            }
            std::vector<float> leg(src_numel, 0.0F);
            in.seekg(data_base + static_cast<std::streamoff>(ent.b0), std::ios::beg);
            in.read(
                reinterpret_cast<char*>(leg.data()),
                static_cast<std::streamsize>(src_numel * sizeof(float))
            );
            if (!in.good()) {
                throw std::runtime_error(
                    "v72 load_safetensors: truncated tensor data on " + s.name
                );
            }
            std::fill(
                h.begin() + static_cast<std::ptrdiff_t>(s.offset),
                h.begin() + static_cast<std::ptrdiff_t>(s.offset + s.numel),
                0.0F
            );
            const Sz pub_copy_cols = (is_leg_pub_v5 || is_leg_priv_v5) ? 112U : 96U;
            const Sz priv_dst_off = (dst_cols == 144U) ? 128U : 112U;
            for (Sz r = 0U; r < rows; ++r) {
                float* dst_row = h.data() + s.offset + r * dst_cols;
                const float* src_row = leg.data() + r * src_cols;
                std::memcpy(dst_row, src_row, pub_copy_cols * sizeof(float));
                if (is_leg_priv_v4) {
                    std::memcpy(dst_row + priv_dst_off, src_row + 96U, 8U * sizeof(float));
                } else if (is_leg_priv_v5) {
                    std::memcpy(dst_row + priv_dst_off, src_row + 112U, 16U * sizeof(float));
                }
            }
            verify_finite_slice(s);
            continue;
        }
        if (ent.b1 < ent.b0 || (ent.b1 - ent.b0) != s.numel * sizeof(float) ||
            ent.b1 > payload_bytes) {
            throw std::runtime_error("v72 load_safetensors: size mismatch on " + s.name);
        }
        in.seekg(data_base + static_cast<std::streamoff>(ent.b0), std::ios::beg);
        in.read(
            reinterpret_cast<char*>(h.data() + s.offset),
            static_cast<std::streamsize>(s.numel * sizeof(float))
        );
        if (!in.good()) {
            throw std::runtime_error("v72 load_safetensors: truncated tensor data on " + s.name);
        }
        verify_finite_slice(s);
    }
    ck(cudaMemcpy(dst_dev, h.data(), total_numel * sizeof(float), cudaMemcpyHostToDevice),
       "v72 load_safetensors upload");
}

}  // namespace

void V72ModelParams::save_safetensors(
    const std::string& path,
    bool use_ema,
    const std::map<std::string, std::string>* metadata
) const {
    const float* src_dev = (use_ema && ema_f32 != nullptr) ? ema_f32 : master_f32;
    save_flat_safetensors_dev(cfg, slices, total_numel, src_dev, path, metadata);
}

void V72ModelParams::save_init_safetensors(
    const std::string& path,
    const std::map<std::string, std::string>* metadata
) const {
    if (init_f32 == nullptr || total_numel == 0U) {
        throw std::runtime_error(
            "v72 save_init_safetensors: init_f32 not snapshotted (call snapshot_init_f32 first)"
        );
    }
    save_flat_safetensors_dev(cfg, slices, total_numel, init_f32, path, metadata);
}

void V72ModelParams::load_init_safetensors(const std::string& path) {
    if (total_numel == 0U) {
        throw std::runtime_error("v72 load_init_safetensors: model params not allocated");
    }
    if (init_f32 == nullptr) {
        ck(cudaMalloc(&init_f32, total_numel * sizeof(float)), "v72 malloc init_f32");
        ck(cudaMemset(init_f32, 0, total_numel * sizeof(float)), "v72 zero init_f32");
    }
    load_flat_safetensors_dev(cfg, slices, total_numel, path, init_f32, false);
    ck(cudaDeviceSynchronize(), "v72 load_init_safetensors sync");
}

bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out);

bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("v72 read_safetensors_metadata_gen: cannot open " + path);
    }
    std::uint64_t hlen = 0ULL;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in.good() || hlen == 0ULL || hlen > (64ULL << 20U)) {
        throw std::runtime_error(
            "v72 read_safetensors_metadata_gen: invalid header length in " + path
        );
    }
    std::string hstr(static_cast<Sz>(hlen), '\0');
    in.read(hstr.data(), static_cast<std::streamsize>(hlen));
    if (!in.good()) {
        throw std::runtime_error("v72 read_safetensors_metadata_gen: truncated header in " + path);
    }
    std::unordered_map<std::string, std::string> meta;
    (void)parse_safetensors_header(hstr, &meta);
    const auto it = meta.find("gen");
    if (it == meta.end() || it->second.empty()) {
        return false;
    }
    std::int64_t parsed = 0;
    const char* const beg = it->second.data();
    const char* const end = beg + it->second.size();
    const auto [ptr, ec] = std::from_chars(beg, end, parsed);
    if (ec != std::errc{} || ptr != end) {
        throw std::runtime_error(
            "v72 read_safetensors_metadata_gen: invalid __metadata__[\"gen\"]=\"" + it->second +
            "\" in " + path
        );
    }
    gen_out = parsed;
    return true;
}

void V72ModelParams::load_safetensors(const std::string& path, bool load_into_ema) const {
    float* dst_dev = (load_into_ema && ema_f32 != nullptr) ? ema_f32 : master_f32;
    load_flat_safetensors_dev(cfg, slices, total_numel, path, dst_dev, true);
    if (!load_into_ema) {
        if (ema_f32 != nullptr) {
            // Keep EMA weights synchronized with loaded master weights so single-GPU RL /
            // resume runs never anchor against stale random initialization!
            ck(cudaMemcpy(
                   ema_f32,
                   master_f32,
                   total_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice
               ),
               "v72 load_safetensors sync ema");
        }
        refresh_hyperball_radii(nullptr);
        sync_bf16_from_f32(nullptr);
    }
    ck(cudaDeviceSynchronize(), "v72 load_safetensors sync");
}

void V72ModelParams::init_privq_from_actor(const V72ModelParams& actor, cudaStream_t stream) const {
    if (!cfg.is_priv_qcritic || actor.cfg.is_priv_qcritic || master_f32 == nullptr ||
        actor.master_f32 == nullptr) {
        return;
    }
    if (cfg.width != actor.cfg.width || cfg.depth != actor.cfg.depth ||
        cfg.heads != actor.cfg.heads || cfg.swiglu_ff != actor.cfg.swiglu_ff ||
        cfg.enable_event_gru != actor.cfg.enable_event_gru ||
        cfg.enable_graph_bias != actor.cfg.enable_graph_bias ||
        cfg.enable_attn_res != actor.cfg.enable_attn_res ||
        cfg.rec_core_len != actor.cfg.rec_core_len || cfg.rec_loops != actor.cfg.rec_loops) {
        return;
    }
    for (const auto& dst_s : slices) {
        if (dst_s.name == "scorer.w_out" || dst_s.name == "scorer.b_out" ||
            dst_s.name == "scorer.w_q_rank4" || dst_s.name == "scorer.b_q_rank4" ||
            dst_s.name == "scorer.w_q_rank4_opp" || dst_s.name == "scorer.b_q_rank4_opp") {
            continue;
        }
        const decltype(slices)::value_type* src_s = nullptr;
        for (const auto& a_s : actor.slices) {
            if (a_s.name == dst_s.name) {
                src_s = &a_s;
                break;
            }
        }
        if (src_s == nullptr) {
            continue;
        }
        if (dst_s.name == "stem.w" && dst_s.shape.size() == 2U && src_s->shape.size() == 2U &&
            dst_s.shape[0] == src_s->shape[0] && dst_s.shape[1] >= src_s->shape[1]) {
            ck(cudaMemsetAsync(master_f32 + dst_s.offset, 0, dst_s.numel * sizeof(float), stream),
               "v72 init_privq zero stem.w");
            ck(cudaMemcpy2DAsync(
                   master_f32 + dst_s.offset,
                   dst_s.shape[1] * sizeof(float),
                   actor.master_f32 + src_s->offset,
                   src_s->shape[1] * sizeof(float),
                   src_s->shape[1] * sizeof(float),
                   dst_s.shape[0],
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "v72 init_privq copy stem.w");
        } else if (dst_s.numel == src_s->numel) {
            ck(cudaMemcpyAsync(
                   master_f32 + dst_s.offset,
                   actor.master_f32 + src_s->offset,
                   dst_s.numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "v72 init_privq copy tensor");
        }
    }
    if (ema_f32 != nullptr) {
        ck(cudaMemcpyAsync(
               ema_f32,
               master_f32,
               total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "v72 init_privq sync ema");
    }
    refresh_hyperball_radii(stream);
    sync_bf16_from_f32(stream);
}

V72OptState::~V72OptState() {
    free_all();
}

void V72OptState::free_all() noexcept {
    if (muon_m_f32 != nullptr)
        (void)cudaFree(muon_m_f32);
    if (adam_m_f32 != nullptr)
        (void)cudaFree(adam_m_f32);
    if (adam_v_f32 != nullptr)
        (void)cudaFree(adam_v_f32);
    if (grad_norm_sq_dev != nullptr)
        (void)cudaFree(grad_norm_sq_dev);
    if (nonfinite_dev != nullptr)
        (void)cudaFree(nonfinite_dev);
    if (muon_scratch_f32 != nullptr)
        (void)cudaFree(muon_scratch_f32);
    muon_m_f32 = adam_m_f32 = adam_v_f32 = grad_norm_sq_dev = muon_scratch_f32 = nullptr;
    muon_scratch_floats = 0U;
    nonfinite_dev = nullptr;
}

void V72OptState::allocate(const V72ModelParams& params) {
    free_all();
    muon_numel = params.muon_numel;
    adamw_numel = params.adamw_numel;
    if (muon_numel > 0U) {
        ck(cudaMalloc(&muon_m_f32, muon_numel * sizeof(float)), "v72 opt muon_m");
        ck(cudaMemset(muon_m_f32, 0, muon_numel * sizeof(float)), "v72 opt zero muon_m");
    }
    if (adamw_numel > 0U) {
        ck(cudaMalloc(&adam_m_f32, adamw_numel * sizeof(float)), "v72 opt adam_m");
        ck(cudaMalloc(&adam_v_f32, adamw_numel * sizeof(float)), "v72 opt adam_v");
        ck(cudaMemset(adam_m_f32, 0, adamw_numel * sizeof(float)), "v72 opt zero adam_m");
        ck(cudaMemset(adam_v_f32, 0, adamw_numel * sizeof(float)), "v72 opt zero adam_v");
    }
    ck(cudaMalloc(&grad_norm_sq_dev, 8U * sizeof(float)), "v72 opt grad_norm");
    ck(cudaMemset(grad_norm_sq_dev, 0, 8U * sizeof(float)), "v72 opt zero grad_norm");
    ck(cudaMalloc(&nonfinite_dev, 2U * sizeof(std::uint32_t)), "v72 opt nonfinite");
    ck(cudaMemset(nonfinite_dev, 0, 2U * sizeof(std::uint32_t)), "v72 opt zero nonfinite");
    muon_scratch_floats = 0U;
    const int H = params.cfg.heads;
    // Cap cross-layer group scratch at 20M floats (~80 MiB: fits 100% of 14m/18m/21m shape groups
    // in a single batched launch while bounding VRAM on 54m+ models).
    constexpr Sz kMaxGroupedScratchFloats = std::size_t{20U} * 1024U * 1024U;

    struct ScratchGroupKey {
        int rows = 0;
        int cols = 0;
        int sl_per = 0;
        bool col_slices = false;
        bool is_row_sphere = false;

        bool operator==(const ScratchGroupKey& o) const noexcept {
            return rows == o.rows && cols == o.cols && sl_per == o.sl_per &&
                col_slices == o.col_slices && is_row_sphere == o.is_row_sphere;
        }
    };

    auto accum_mode_scratch = [&](bool per_head_mode) {
        std::vector<std::pair<ScratchGroupKey, int>> groups;
        for (const auto& sp : params.muon_specs) {
            const bool ph = per_head_mode && sp.is_attn_head && H > 0;
            const int sl_per = ph ? (sp.col_slices ? H : (4 * H)) : sp.num_slices;
            const int r = ph ? (sp.col_slices ? sp.rows : (sp.rows / sl_per)) : (sp.rows / sl_per);
            const int c = ph ? (sp.col_slices ? (sp.cols / sl_per) : sp.cols) : sp.cols;
            const bool cs = ph && sp.col_slices;
            muon_scratch_floats =
                std::max(muon_scratch_floats, v72_muon_scratch_floats(r, c, sl_per));
            const ScratchGroupKey gk{r, c, sl_per, cs, sp.is_row_sphere};
            bool found = false;
            for (auto& [k, cnt] : groups) {
                if (k == gk) {
                    ++cnt;
                    found = true;
                    break;
                }
            }
            if (!found) {
                groups.emplace_back(gk, 1);
            }
        }
        for (const auto& [gk, cnt] : groups) {
            const int batch_items = std::min(cnt, kV72MuonMaxGroupSpecs);
            const Sz need = v72_muon_scratch_floats(gk.rows, gk.cols, batch_items * gk.sl_per);
            const Sz single = v72_muon_scratch_floats(gk.rows, gk.cols, gk.sl_per);
            const Sz bounded = (need <= kMaxGroupedScratchFloats)
                ? need
                : std::max(single, kMaxGroupedScratchFloats);
            muon_scratch_floats = std::max(muon_scratch_floats, bounded);
        }
    };
    accum_mode_scratch(false);
    accum_mode_scratch(true);
    if (muon_scratch_floats > 0U) {
        ck(cudaMalloc(&muon_scratch_f32, muon_scratch_floats * sizeof(float)), "v72 muon scratch");
        ck(cudaMemset(muon_scratch_f32, 0, muon_scratch_floats * sizeof(float)),
           "v72 zero muon scratch");
    }
}

void V72OptState::reset_gen_stats(cudaStream_t stream) const {
    if (grad_norm_sq_dev != nullptr) {
        ck(cudaMemsetAsync(grad_norm_sq_dev + 4, 0, 4U * sizeof(float), stream),
           "v72 reset gn max");
    }
    if (nonfinite_dev != nullptr) {
        ck(cudaMemsetAsync(nonfinite_dev + 1, 0, sizeof(std::uint32_t), stream), "v72 reset nf");
    }
}

void v72_accum_opt_gen_stats(
    float* grad_norm_sq5_dev,
    std::uint32_t* nonfinite2_dev,
    cudaStream_t stream
) {
    v72_accum_opt_gen_stats_kernel<<<1U, 32U, 0U, stream>>>(grad_norm_sq5_dev, nonfinite2_dev);
}

V72ModelWorkspace::~V72ModelWorkspace() {
    free_all();
}

void V72ModelWorkspace::free_all() noexcept {
    // Drain secondary stream_dw and destroy captured graphs BEFORE freeing arena/cublas_ws/cublas_lt.
    // Never synchronize borrowed active_stream here (owner may already have destroyed it).
    gh200_exec.reset();
    active_stream = nullptr;
    bwd_scalar_scratch = nullptr;
    if (arena != nullptr)
        (void)cudaFree(arena);
    arena = nullptr;
    arena_bytes = 0U;
    if (eg_ws_buf != nullptr)
        (void)cudaFree(eg_ws_buf);
    eg_ws_buf = nullptr;
    eg_ws_floats = 0U;
    if (cublas_ws != nullptr)
        (void)cudaFree(cublas_ws);
    cublas_ws = nullptr;
    cublas_ws_bytes = 0U;
    if (cublas_lt != nullptr) {
        (void)cublasLtDestroy(cublas_lt);
        cublas_lt = nullptr;
    }
    if (cublas != nullptr) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
}

void V72ModelWorkspace::allocate(
    const V72ModelConfig& config,
    int max_b,
    int max_c,
    bool infer_only,
    bool enable_qboost_4seat_opt
) {
    free_all();
    cfg = config;
    enable_qboost_4seat = enable_qboost_4seat_opt && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4;
    max_batch = max_b;
    max_cands = max_c;
    inference_only = infer_only;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("V72ModelWorkspace: cublasCreate failed");
    }
    if (cublasLtCreate(&cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("V72ModelWorkspace: cublasLtCreate failed");
    }
    cublas_ws_bytes =
        gh200::v72_use_gh200_opt() ? gh200::v72_gh200_cublas_ws_bytes() : (32U * 1024U * 1024U);
    ck(cudaMalloc(&cublas_ws, cublas_ws_bytes), "V72ModelWorkspace cublas_ws");
    ck(cudaMemset(cublas_ws, 0, cublas_ws_bytes), "v72 zero cublas_ws");
    (void)cublasSetWorkspace(cublas, cublas_ws, cublas_ws_bytes);
    (void)cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
    const int max_ev = cfg.effective_max_events();
    if (cfg.enable_event_gru) {
        EventGruConfig ecfg{max_b, max_ev, cfg.event_dim, cfg.event_conv_k, false};
        eg_ws_floats = v72_event_gru_workspace_floats(ecfg, !inference_only);
        ck(cudaMalloc(&eg_ws_buf, eg_ws_floats * sizeof(float)), "v72 eg_ws_buf");
        ck(cudaMemset(eg_ws_buf, 0, eg_ws_floats * sizeof(float)), "v72 zero eg_ws_buf");
    }

    const Sz B = static_cast<Sz>(max_b);
    const Sz R = B * 39U;
    const Sz W = static_cast<Sz>(cfg.width);
    const Sz H = static_cast<Sz>(cfg.heads);
    const Sz F = static_cast<Sz>(cfg.swiglu_ff);
    const Sz C = static_cast<Sz>(max_c);
    const Sz De = static_cast<Sz>(cfg.event_dim);

    Sz bytes = 0U;
    auto reserve = [&](Sz n_elems, Sz elem_sz) -> Sz {
        bytes = align_up(bytes, 256U);
        const Sz off = bytes;
        bytes += n_elems * elem_sz;
        return off;
    };

    const Sz o_xwire = reserve(R * static_cast<Sz>(cfg.wire_width), 2U);
    const Sz o_xext = cfg.is_v73_wire() ? reserve(R * static_cast<Sz>(cfg.tok_ext_cols()), 2U) : 0U;
    const Sz o_stsp = reserve(R * W, 2U);
    const Sz o_stpre = reserve(R * W, 2U);
    const Sz o_stnorm = reserve(R * W, 2U);
    const Sz o_strstd = reserve(R, 4U);
    const Sz o_egtok_f = reserve(R * 2U * De, 4U);
    const Sz o_egtok_b = reserve(R * 2U * De, 2U);
    const Sz o_egproj = reserve(R * W, 2U);
    const bool save_eg = cfg.enable_event_gru && !inference_only;
    const Sz eg_tbd = static_cast<Sz>(max_ev) * B * De;
    const Sz o_eg_x0 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_c1 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_c2 = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_h = save_eg ? reserve(eg_tbd, 4U) : 0U;
    const Sz o_eg_g = save_eg ? reserve(3U * eg_tbd, 4U) : 0U;

    const int eff_d = cfg.effective_depth();
    Sz o_resh[2 * kV72MaxDepth + 1]{}, o_arout[2 * kV72MaxDepth + 1]{};
    Sz o_aral[2 * kV72MaxDepth + 1]{}, o_arrs[2 * kV72MaxDepth + 1]{};
    const bool need_ar_out = cfg.enable_attn_res || (cfg.rec_core_len > 0 && cfg.rec_loops > 1);
    if (!inference_only) {
        for (int s = 0; s < 2 * eff_d + 1; ++s) {
            o_resh[s] = reserve(R * W, 2U);
            o_arout[s] = reserve(R * W, 2U);
            o_aral[s] = reserve(R * 8U, 4U);
            o_arrs[s] = reserve(R * 8U, 4U);
        }
    } else {
        // Inference-only aliasing: non-boundary residual slots ping-pong across 2 buffers;
        // Block-AttnRes boundary checkpoints (s % 4 == 0) keep dedicated slots (<= 9 total).
        const Sz o_pp[2] = {reserve(R * W, 2U), reserve(R * W, 2U)};
        const Sz o_ar_shared = need_ar_out ? reserve(R * W, 2U) : 0U;
        const Sz o_al_shared = cfg.enable_attn_res ? reserve(R * 8U, 4U) : 0U;
        const Sz o_rs_shared = cfg.enable_attn_res ? reserve(R * 8U, 4U) : 0U;
        constexpr int kSubsPerBlk = 2 * kV72LayersPerAttnResBlock;
        for (int s = 0; s < 2 * eff_d + 1; ++s) {
            if (cfg.enable_attn_res && (s % kSubsPerBlk) == 0) {
                o_resh[s] = reserve(R * W, 2U);
            } else {
                o_resh[s] = o_pp[s & 1];
            }
            o_arout[s] = o_ar_shared;
            o_aral[s] = o_al_shared;
            o_arrs[s] = o_rs_shared;
        }
    }
    const Sz o_dresh_base =
        !inference_only ? reserve(static_cast<Sz>(2 * eff_d + 1) * R * W, 2U) : 0U;

    Sz o_lna[kV72MaxDepth]{}, o_lnar[kV72MaxDepth]{}, o_qgkv[kV72MaxDepth]{};
    Sz o_qn[kV72MaxDepth]{}, o_kn[kV72MaxDepth]{}, o_rq[kV72MaxDepth]{}, o_rk[kV72MaxDepth]{};
    Sz o_araw[kV72MaxDepth]{}, o_agat[kV72MaxDepth]{}, o_alse[kV72MaxDepth]{};
    Sz o_bsh[kV72MaxDepth]{}, o_lnf[kV72MaxDepth]{}, o_lnfr[kV72MaxDepth]{};
    Sz o_gu[kV72MaxDepth]{}, o_act[kV72MaxDepth]{};
    const int n_layer_slots = inference_only ? 1 : eff_d;
    for (int l = 0; l < n_layer_slots; ++l) {
        o_lna[l] = reserve(R * W, 2U);
        o_lnar[l] = reserve(R, 4U);
        o_qgkv[l] = reserve(R * 4U * W, 2U);
        o_qn[l] = reserve(R * W, 2U);
        o_kn[l] = reserve(R * W, 2U);
        o_rq[l] = reserve(R * H, 4U);
        o_rk[l] = reserve(R * H, 4U);
        o_araw[l] = reserve(R * W, 2U);
        o_agat[l] = reserve(R * W, 2U);
        o_alse[l] = reserve(R * H, 4U);
        o_bsh[l] = cfg.enable_graph_bias ? reserve(B * H * 39U * 39U, 2U) : 0U;
        o_lnf[l] = reserve(R * W, 2U);
        o_lnfr[l] = reserve(R, 4U);
        o_gu[l] = reserve(R * 2U * F, 2U);
        o_act[l] = reserve(R * F, 2U);
    }
    if (inference_only) {
        for (int l = 1; l < eff_d; ++l) {
            o_lna[l] = o_lna[0];
            o_lnar[l] = o_lnar[0];
            o_qgkv[l] = o_qgkv[0];
            o_qn[l] = o_qn[0];
            o_kn[l] = o_kn[0];
            o_rq[l] = o_rq[0];
            o_rk[l] = o_rk[0];
            o_araw[l] = o_araw[0];
            o_agat[l] = o_agat[0];
            o_alse[l] = o_alse[0];
            o_bsh[l] = o_bsh[0];
            o_lnf[l] = o_lnf[0];
            o_lnfr[l] = o_lnfr[0];
            o_gu[l] = o_gu[0];
            o_act[l] = o_act[0];
        }
    }

    const Sz o_enc = reserve(R * W, 2U);
    const Sz o_frstd = reserve(R, 4U);
    const Sz o_tiles = reserve(B * 34U * W, 2U);
    const Sz o_seats = reserve(B * 4U * W, 2U);
    const Sz o_glob = reserve(B * W, 2U);

    const Sz o_tprim = reserve(B * 34U * W, 2U);
    const Sz o_tedit = reserve(B * 34U * W, 2U);
    const Sz o_sproj = reserve(B * 4U * W, 2U);
    const Sz o_gproj = reserve(B * W, 2U);
    const Sz o_hsproj = cfg.is_v73_wire() ? reserve(B * W, 2U) : 0U;
    const Sz o_shpre = reserve(C * W, 2U);
    const Sz o_shact = reserve(C * W, 2U);
    const Sz o_smpre = reserve(C * W, 2U);
    const Sz o_smact = reserve(C * W, 2U);
    const Sz o_lraw = reserve(C, 4U);
    const Sz o_lout = reserve(C, 4U);
    const bool has_ct = (!cfg.is_priv_qcritic && cfg.enable_cand_target);
    const Sz o_ctlog = has_ct ? reserve(C * static_cast<Sz>(kV73CandTargetDim), 4U) : 0U;
    const bool has_qpub = (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4);
    const Sz o_qpub = has_qpub ? reserve(C * 4U, 4U) : 0U;
    const bool has_dq = (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4);
    const bool has_dq_opp = has_dq && enable_qboost_4seat;
    const Sz o_qrk4 = has_dq ? reserve(C * 4U, 4U) : 0U;
    const Sz o_qrk4_opp = has_dq_opp ? reserve(C * 12U, 4U) : 0U;
    const Sz o_aq4 = has_dq_opp ? reserve(C * 4U, 4U) : 0U;

    const Sz o_pmap = reserve(B * 4U * W, 2U);
    const Sz o_pmaw = reserve(B * 4U * 39U, 4U);
    const Sz o_crh0 = reserve(B * W, 2U);
    const Sz o_sb1r = reserve(B * W, 2U);
    const Sz o_crh1 = reserve(B * W, 2U);
    const Sz o_sb1rs = reserve(B, 4U);
    const Sz o_sb2r = reserve(B * W, 2U);
    const Sz o_crh2 = reserve(B * W, 2U);
    const Sz o_sb2rs = reserve(B, 4U);
    const Sz o_rk4 = reserve(B * 16U, 4U);
    const Sz o_hlg = reserve(B * static_cast<Sz>(cfg.hl_gauss_bins), 4U);

    const Sz o_b1s = reserve(B * 4U * kV72BeliefRank, 4U);
    const Sz o_b1t = reserve(B * 37U * kV72BeliefRank, 4U);
    const Sz o_b1l = reserve(B * 4U * 37U, 4U);
    const Sz o_b1p = reserve(B * 4U * 37U, 4U);
    const Sz o_b2w = reserve(B * 3U * 34U, 4U);
    const Sz o_b2d = reserve(B * 3U * 34U, 4U);
    const bool has_rd = (!cfg.is_priv_qcritic && cfg.enable_reading_heads);
    const Sz o_rd_opp = has_rd ? reserve(B * 3U * static_cast<Sz>(kV73ReadingOppDim), 4U) : 0U;
    const Sz o_rd_tile = has_rd ? reserve(B * 34U * static_cast<Sz>(kV73ReadingTileDim), 4U) : 0U;

    const bool tr = !inference_only;
    const bool need_b_scratch = tr || !cfg.is_priv_qcritic;
    const Sz o_denc = tr ? reserve(R * W, 4U) : 0U;
    const Sz o_dw0 = reserve(R * W, 2U);  // also forward W_o/W_down/ext_proj/hero_seat scratch
    const Sz o_dw1 = tr ? reserve(R * W, 2U) : 0U;
    const Sz o_d4w = tr ? reserve(R * 4U * W, 2U) : 0U;
    const Sz o_d2f = tr ? reserve(R * 2U * F, 2U) : 0U;
    const Sz o_df = tr ? reserve(R * F, 2U) : 0U;
    const Sz o_dbsh = (tr && cfg.enable_graph_bias) ? reserve(B * H * 39U * 39U, 4U) : 0U;

    const Sz o_dl = tr ? reserve(C, 4U) : 0U;
    const Sz o_dlr = tr ? reserve(C, 4U) : 0U;
    const Sz o_dqrk4 = (tr && has_dq) ? reserve(C * 4U, 4U) : 0U;
    const Sz o_dqrk4_opp = (tr && has_dq_opp) ? reserve(C * 12U, 4U) : 0U;
    const Sz o_dsma = tr ? reserve(C * W, 2U) : 0U;
    const Sz o_dsmp = reserve(C * W, 2U);  // also forward scorer mid pre-act scratch
    const Sz o_dsha = tr ? reserve(C * W, 2U) : 0U;
    // Also forward/backward B1/B2 scratch: must hold at least B*37*kV72BeliefRank floats for W < 192.
    const Sz o_dtpf = need_b_scratch
        ? reserve(std::max<Sz>(B * 34U * W, B * 37U * static_cast<Sz>(kV72BeliefRank)), 4U)
        : 0U;
    const Sz o_dtef = tr ? reserve(B * 34U * W, 4U) : 0U;
    const Sz o_dspf = tr ? reserve(B * 4U * W, 4U) : 0U;
    const Sz o_dgpf = tr ? reserve(B * W, 4U) : 0U;
    const Sz o_dhspf = (tr && cfg.is_v73_wire()) ? reserve(B * W, 4U) : 0U;
    const Sz o_dtpb = tr ? reserve(B * 34U * W, 2U) : 0U;
    const Sz o_dteb = tr ? reserve(B * 34U * W, 2U) : 0U;
    const Sz o_dspb = tr ? reserve(B * 4U * W, 2U) : 0U;
    const Sz o_dgpb = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dhspb = (tr && cfg.is_v73_wire()) ? reserve(B * W, 2U) : 0U;
    const Sz o_dct = (tr && has_ct) ? reserve(C * static_cast<Sz>(kV73CandTargetDim), 4U) : 0U;
    const Sz o_dqpub = (tr && has_qpub) ? reserve(C * 4U, 4U) : 0U;
    const Sz o_drd_opp =
        (tr && has_rd) ? reserve(B * 3U * static_cast<Sz>(kV73ReadingOppDim), 4U) : 0U;
    const Sz o_drd_tile =
        (tr && has_rd) ? reserve(B * 34U * static_cast<Sz>(kV73ReadingTileDim), 4U) : 0U;
    const Sz o_dtib =
        need_b_scratch ? reserve(B * 34U * W, 2U) : 0U;  // also forward B1 tok scratch
    const Sz o_dseb = tr ? reserve(B * 4U * W, 2U) : 0U;
    const Sz o_dglb = tr ? reserve(B * W, 2U) : 0U;

    const Sz o_drk4 = tr ? reserve(B * 16U, 4U) : 0U;
    const Sz o_dhlg = tr ? reserve(B * static_cast<Sz>(cfg.hl_gauss_bins), 4U) : 0U;
    const Sz o_dch2 = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dch1 = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dsbr = tr ? reserve(B * W, 2U) : 0U;
    const Sz o_dch0 = reserve(B * W, 2U);  // also forward critic h0 pre-act scratch
    const Sz o_dpmp = tr ? reserve(B * 4U * W, 2U) : 0U;

    const Sz o_db1l = tr ? reserve(B * 4U * 37U, 4U) : 0U;
    const Sz o_db1s = tr ? reserve(B * 4U * kV72BeliefRank, 4U) : 0U;
    const Sz o_db1t = tr ? reserve(B * 37U * kV72BeliefRank, 4U) : 0U;
    const Sz o_db2w = tr ? reserve(B * 3U * 34U, 4U) : 0U;
    const Sz o_db2d = tr ? reserve(B * 3U * 34U, 4U) : 0U;
    const Sz o_degs = tr ? reserve(R * 2U * De, 4U) : 0U;
    const Sz o_bwd_sc = tr ? reserve(8U, 4U) : 0U;

    arena_bytes = align_up(bytes, 256U);
    ck(cudaMalloc(&arena, arena_bytes), "V72ModelWorkspace malloc arena");
    ck(cudaMemset(arena, 0, arena_bytes), "V72ModelWorkspace zero arena");

    auto* base = static_cast<std::uint8_t*>(arena);
    auto ptr_b = [&](Sz off) {
        return reinterpret_cast<Bf16*>(base + off);
    };
    auto ptr_f = [&](Sz off) {
        return reinterpret_cast<float*>(base + off);
    };

    x_wire_bf16 = ptr_b(o_xwire);
    x_ext_bf16 = cfg.is_v73_wire() ? ptr_b(o_xext) : nullptr;
    stem_spatial = ptr_b(o_stsp);
    stem_pre = ptr_b(o_stpre);
    stem_norm = ptr_b(o_stnorm);
    stem_rstd = ptr_f(o_strstd);
    eg_tokens_2d_f32 = ptr_f(o_egtok_f);
    eg_tokens_2d_bf16 = ptr_b(o_egtok_b);
    eg_proj_bf16 = ptr_b(o_egproj);
    eg_cache_x0 = save_eg ? ptr_f(o_eg_x0) : nullptr;
    eg_cache_c1 = save_eg ? ptr_f(o_eg_c1) : nullptr;
    eg_cache_c2 = save_eg ? ptr_f(o_eg_c2) : nullptr;
    eg_cache_h = save_eg ? ptr_f(o_eg_h) : nullptr;
    eg_cache_gates = save_eg ? ptr_f(o_eg_g) : nullptr;
    d_res_hist_base = tr ? ptr_b(o_dresh_base) : nullptr;
    for (int s = 0; s < 2 * eff_d + 1; ++s) {
        res_hist[s] = ptr_b(o_resh[s]);
        ar_out[s] = need_ar_out ? ptr_b(o_arout[s]) : nullptr;
        ar_alpha[s] = cfg.enable_attn_res ? ptr_f(o_aral[s]) : nullptr;
        ar_rstd[s] = cfg.enable_attn_res ? ptr_f(o_arrs[s]) : nullptr;
        d_res_hist[s] = tr ? (d_res_hist_base + static_cast<Sz>(s) * R * W) : nullptr;
    }
    for (int l = 0; l < eff_d; ++l) {
        ln_attn_out[l] = ptr_b(o_lna[l]);
        ln_attn_rstd[l] = ptr_f(o_lnar[l]);
        qgkv[l] = ptr_b(o_qgkv[l]);
        q_norm[l] = ptr_b(o_qn[l]);
        k_norm[l] = ptr_b(o_kn[l]);
        rstd_q[l] = ptr_f(o_rq[l]);
        rstd_k[l] = ptr_f(o_rk[l]);
        attn_raw[l] = ptr_b(o_araw[l]);
        attn_gated[l] = ptr_b(o_agat[l]);
        attn_lse[l] = ptr_f(o_alse[l]);
        b_shared[l] = cfg.enable_graph_bias ? ptr_b(o_bsh[l]) : nullptr;
        ln_ffn_out[l] = ptr_b(o_lnf[l]);
        ln_ffn_rstd[l] = ptr_f(o_lnfr[l]);
        ffn_gu[l] = ptr_b(o_gu[l]);
        ffn_act[l] = ptr_b(o_act[l]);
    }
    encoded = ptr_b(o_enc);
    final_rstd = ptr_f(o_frstd);
    tiles = ptr_b(o_tiles);
    seats = ptr_b(o_seats);
    glob = ptr_b(o_glob);
    tile_prim = ptr_b(o_tprim);
    tile_edit = ptr_b(o_tedit);
    seat_proj = ptr_b(o_sproj);
    glob_proj = ptr_b(o_gproj);
    hero_seat_proj = cfg.is_v73_wire() ? ptr_b(o_hsproj) : nullptr;
    sc_hpre = ptr_b(o_shpre);
    sc_hact = ptr_b(o_shact);
    sc_mid_pre = ptr_b(o_smpre);
    sc_mid_act = ptr_b(o_smact);
    logits_raw = ptr_f(o_lraw);
    logits_out = ptr_f(o_lout);
    cand_target_logits = has_ct ? ptr_f(o_ctlog) : nullptr;
    actor_q_pub_rank4_logits = has_qpub ? ptr_f(o_qpub) : nullptr;
    q_rank4_logits = has_dq ? ptr_f(o_qrk4) : nullptr;
    q_rank4_opp_logits = has_dq_opp ? ptr_f(o_qrk4_opp) : nullptr;
    action_q4_rel = has_dq_opp ? ptr_f(o_aq4) : nullptr;
    pma_pooled = ptr_b(o_pmap);
    pma_attn_w = ptr_f(o_pmaw);
    cr_h0 = ptr_b(o_crh0);
    cr_sb1_res = ptr_b(o_sb1r);
    cr_h1 = ptr_b(o_crh1);
    cr_sb1_rstd = ptr_f(o_sb1rs);
    cr_sb2_res = ptr_b(o_sb2r);
    cr_h2 = ptr_b(o_crh2);
    cr_sb2_rstd = ptr_f(o_sb2rs);
    rank4_logits = ptr_f(o_rk4);
    hlgauss_logits = ptr_f(o_hlg);
    b1_seat_p = ptr_f(o_b1s);
    b1_tile_p = ptr_f(o_b1t);
    b1_logits = ptr_f(o_b1l);
    b1_probs = ptr_f(o_b1p);
    b2_wait_logits = ptr_f(o_b2w);
    b2_danger_logits = ptr_f(o_b2d);
    read_opp_logits = has_rd ? ptr_f(o_rd_opp) : nullptr;
    read_tile_logits = has_rd ? ptr_f(o_rd_tile) : nullptr;
    d_encoded_f32 = tr ? ptr_f(o_denc) : nullptr;
    d_tmp_w0 = ptr_b(o_dw0);
    d_tmp_w1 = tr ? ptr_b(o_dw1) : nullptr;
    d_tmp_4w = tr ? ptr_b(o_d4w) : nullptr;
    d_tmp_2f = tr ? ptr_b(o_d2f) : nullptr;
    d_tmp_f = tr ? ptr_b(o_df) : nullptr;
    d_b_shared_f32 = (tr && cfg.enable_graph_bias) ? ptr_f(o_dbsh) : nullptr;
    d_logits_f32 = tr ? ptr_f(o_dl) : nullptr;
    d_logits_raw_f32 = tr ? ptr_f(o_dlr) : nullptr;
    d_q_rank4_f32 = (tr && has_dq) ? ptr_f(o_dqrk4) : nullptr;
    d_q_rank4_opp_f32 = (tr && has_dq_opp) ? ptr_f(o_dqrk4_opp) : nullptr;
    d_sc_mid_act = tr ? ptr_b(o_dsma) : nullptr;
    d_sc_mid_pre = ptr_b(o_dsmp);
    d_sc_hact = tr ? ptr_b(o_dsha) : nullptr;
    d_tile_prim_f32 = need_b_scratch ? ptr_f(o_dtpf) : nullptr;
    d_tile_edit_f32 = tr ? ptr_f(o_dtef) : nullptr;
    d_seat_proj_f32 = tr ? ptr_f(o_dspf) : nullptr;
    d_glob_proj_f32 = tr ? ptr_f(o_dgpf) : nullptr;
    d_hero_seat_proj_f32 = (tr && cfg.is_v73_wire()) ? ptr_f(o_dhspf) : nullptr;
    d_tile_prim_bf16 = tr ? ptr_b(o_dtpb) : nullptr;
    d_tile_edit_bf16 = tr ? ptr_b(o_dteb) : nullptr;
    d_seat_proj_bf16 = tr ? ptr_b(o_dspb) : nullptr;
    d_glob_proj_bf16 = tr ? ptr_b(o_dgpb) : nullptr;
    d_hero_seat_proj_bf16 = (tr && cfg.is_v73_wire()) ? ptr_b(o_dhspb) : nullptr;
    d_cand_target_f32 = (tr && has_ct) ? ptr_f(o_dct) : nullptr;
    d_actor_q_pub_rank4_f32 = (tr && has_qpub) ? ptr_f(o_dqpub) : nullptr;
    d_read_opp_f32 = (tr && has_rd) ? ptr_f(o_drd_opp) : nullptr;
    d_read_tile_f32 = (tr && has_rd) ? ptr_f(o_drd_tile) : nullptr;
    d_tiles_bf16 = need_b_scratch ? ptr_b(o_dtib) : nullptr;
    d_seats_bf16 = tr ? ptr_b(o_dseb) : nullptr;
    d_glob_bf16 = tr ? ptr_b(o_dglb) : nullptr;
    d_rank4_f32 = tr ? ptr_f(o_drk4) : nullptr;
    d_hlgauss_f32 = tr ? ptr_f(o_dhlg) : nullptr;
    d_cr_h2 = tr ? ptr_b(o_dch2) : nullptr;
    d_cr_h1 = tr ? ptr_b(o_dch1) : nullptr;
    d_cr_sb_res = tr ? ptr_b(o_dsbr) : nullptr;
    d_cr_h0 = ptr_b(o_dch0);
    d_pma_pooled = tr ? ptr_b(o_dpmp) : nullptr;
    d_b1_logits_f32 = tr ? ptr_f(o_db1l) : nullptr;
    d_b1_seat_p_f32 = tr ? ptr_f(o_db1s) : nullptr;
    d_b1_tile_p_f32 = tr ? ptr_f(o_db1t) : nullptr;
    d_b2_wait_f32 = tr ? ptr_f(o_db2w) : nullptr;
    d_b2_danger_f32 = tr ? ptr_f(o_db2d) : nullptr;
    d_eg_tokens_2d_f32 = tr ? ptr_f(o_degs) : nullptr;
    bwd_scalar_scratch = tr ? ptr_f(o_bwd_sc) : nullptr;
}

void v72_model_optimizer_step(
    V72ModelParams& params,
    V72OptState& opt,
    V72ModelWorkspace& ws,
    const V72OptConfig& ocfg,
    cudaStream_t stream
) {
    // 1. Global gradient norm + nonfinite check across entire flat grad buffer.
    ck(cudaMemsetAsync(opt.grad_norm_sq_dev, 0, 4U * sizeof(float), stream), "v72 zero norm");
    ck(cudaMemsetAsync(opt.nonfinite_dev, 0, sizeof(std::uint32_t), stream), "v72 zero nonfin");
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        params.grad_f32,
        0U,
        params.muon_numel,
        params.total_numel,
        params.total_numel,
        opt.grad_norm_sq_dev,
        opt.nonfinite_dev,
        stream
    );
    v72_accum_opt_gen_stats(opt.grad_norm_sq_dev, opt.nonfinite_dev, stream);
    if (ocfg.max_grad_norm > 0.0F) {
        const Sz vecs = (params.total_numel + 3U) / 4U;
        const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
        v72_scale_grads_kernel<<<blocks, 256U, 0U, stream>>>(
            params.grad_f32,
            opt.grad_norm_sq_dev,
            opt.nonfinite_dev,
            ocfg.max_grad_norm,
            params.total_numel
        );
    }
    if (params.cfg.enable_s3_equiv) {
        project_s3_equiv_ptrs(params.grad, nullptr, params.cfg, stream);
    }

    // 2. Region A: Cross-layer shape-grouped Polar-Express / Pion MuonV72 (+ Hyperball, Muown & L2-Init).
    const bool use_pion_recipe = ocfg.per_head_pion || (ocfg.ns_mode != V72NsMode::PolarExpress5);
    const int H = params.cfg.heads;
    const float v73_lr_mult =
        (ocfg.v73_new_layer_lr_mult > 0.0F) ? ocfg.v73_new_layer_lr_mult : 1.0F;
    const float eff_l2_init_wd =
        (ocfg.l2_init_wd > 0.0F && params.init_f32 != nullptr) ? ocfg.l2_init_wd : 0.0F;

    struct MuonBatchGroup {
        MuonV72Config cfg{};
        std::vector<MuonV72GroupItem> items;
    };

    std::vector<MuonBatchGroup> muon_groups;
    muon_groups.reserve(12U);
    for (Sz i = 0U; i < params.muon_specs.size(); ++i) {
        const auto& sp = params.muon_specs[i];
        const bool use_per_head = ocfg.per_head_pion && sp.is_attn_head && H > 0;
        MuonV72Config mcfg{};
        if (use_per_head) {
            const int ph_slices = sp.col_slices ? H : (4 * H);
            mcfg.rows = sp.col_slices ? sp.rows : (sp.rows / ph_slices);
            mcfg.cols = sp.col_slices ? (sp.cols / ph_slices) : sp.cols;
            mcfg.num_slices = ph_slices;
            mcfg.col_slices = sp.col_slices;
            mcfg.ns_mode = V72NsMode::Pion23;
        } else {
            mcfg.rows = sp.rows / sp.num_slices;
            mcfg.cols = sp.cols;
            mcfg.num_slices = sp.num_slices;
            mcfg.col_slices = false;
            mcfg.ns_mode = use_pion_recipe
                ? ((ocfg.ns_mode == V72NsMode::Pion23 && !ocfg.per_head_pion) ? V72NsMode::Pion23
                                                                              : V72NsMode::Pion32)
                : V72NsMode::PolarExpress5;
        }
        mcfg.lr = sp.is_v73_new_layer ? (ocfg.lr_muon * v73_lr_mult) : ocfg.lr_muon;
        mcfg.beta1 = ocfg.muon_momentum;
        mcfg.weight_decay = (ocfg.enable_hyperball || sp.is_row_sphere) ? 0.0F : ocfg.muon_wd;
        mcfg.l2_init_wd = (ocfg.enable_hyperball || sp.is_row_sphere) ? 0.0F : eff_l2_init_wd;
        mcfg.max_grad_norm = 0.0F;
        mcfg.cautious_wd = ocfg.cautious_wd;
        mcfg.bf16_ns = ocfg.bf16_ns;
        mcfg.allow_tf32 = false;  // P2-04: exact IEEE FP32 NS parity with TPU Precision.HIGHEST
        mcfg.enable_hyperball = ocfg.enable_hyperball;
        mcfg.row_tangent_proj = ocfg.enable_hyperball && sp.is_row_sphere;
        mcfg.step = static_cast<std::uint32_t>(std::max(1, ocfg.step_idx));
        const std::uint64_t seed =
            (static_cast<std::uint64_t>(ocfg.step_idx) << 16U) ^ static_cast<std::uint64_t>(i);
        const MuonV72GroupItem item{
            sp.offset,
            use_per_head ? sp.radius_off_perhead : sp.radius_off_whole,
            seed
        };

        MuonBatchGroup* grp = nullptr;
        for (auto& g : muon_groups) {
            if (g.cfg.rows == mcfg.rows && g.cfg.cols == mcfg.cols &&
                g.cfg.num_slices == mcfg.num_slices && g.cfg.col_slices == mcfg.col_slices &&
                g.cfg.ns_mode == mcfg.ns_mode && g.cfg.enable_hyperball == mcfg.enable_hyperball &&
                g.cfg.row_tangent_proj == mcfg.row_tangent_proj &&
                g.cfg.weight_decay == mcfg.weight_decay && g.cfg.l2_init_wd == mcfg.l2_init_wd &&
                g.cfg.lr == mcfg.lr) {
                grp = &g;
                break;
            }
        }
        if (grp == nullptr) {
            muon_groups.push_back(MuonBatchGroup{mcfg, {}});
            grp = &muon_groups.back();
        }
        grp->items.push_back(item);
    }

    for (const auto& grp : muon_groups) {
        const Sz per_item_floats =
            v72_muon_scratch_floats(grp.cfg.rows, grp.cfg.cols, grp.cfg.num_slices);
        int max_chunk = kV72MuonMaxGroupSpecs;
        if (per_item_floats > 0U && opt.muon_scratch_floats >= per_item_floats) {
            const Sz fit = opt.muon_scratch_floats / per_item_floats;
            if (fit < static_cast<Sz>(max_chunk)) {
                max_chunk = static_cast<int>(fit);
            }
        } else {
            max_chunk = 1;
        }
        max_chunk = std::max(1, max_chunk);
        const int n_items = static_cast<int>(grp.items.size());
        for (int off = 0; off < n_items; off += max_chunk) {
            const int cnt = std::min(max_chunk, n_items - off);
            MuonV72GroupViews gv{};
            gv.weight_f32 = params.master_f32;
            gv.weight_bf16 = params.weight_bf16;
            gv.grad_f32 = params.grad_f32;
            gv.mom_f32 = opt.muon_m_f32;
            gv.scratch_f32 = opt.muon_scratch_f32;
            gv.grad_norm_sq = opt.grad_norm_sq_dev;
            gv.nonfinite_flag = opt.nonfinite_dev;
            gv.hyperball_radii_f32 = (grp.cfg.enable_hyperball && !grp.cfg.row_tangent_proj)
                ? params.hyperball_radii_f32
                : nullptr;
            gv.weight_init_f32 = (grp.cfg.l2_init_wd > 0.0F && !grp.cfg.enable_hyperball &&
                                  !grp.cfg.row_tangent_proj)
                ? params.init_f32
                : nullptr;
            gv.items = grp.items.data() + off;
            gv.num_items = cnt;
            launch_v72_muon_group_step(ws.cublas, grp.cfg, gv, stream);
        }
    }

    // 3. SimBaV2 unit-sphere L2 weight projection on w_sb1, w_sb2 (nonfinite-guarded).
    //    Deferred to Smooth-GPA when skip_simbav2_proj is set so row normalization does not
    //    corrupt dz = y_in - y_old before Eq. 12 displacement blending.
    if (!ocfg.skip_simbav2_proj) {
        const int W = params.cfg.width;
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            params.f32.w_sb1,
            params.bf16.w_sb1,
            1.0e-6F,
            stream,
            opt.nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            params.f32.w_sb2,
            params.bf16.w_sb2,
            1.0e-6F,
            stream,
            opt.nonfinite_dev
        );
    }

    // 4. Region B: Single fused AdamW pass across all 1D/emb/stem/GRU/head params, applying
    //    fan-in-matched event_gru_dw_lr_mult on dw1_w/dw2_w, v73_new_layer_lr_mult on
    //    zero-init v7.3 lanes, and optional L2-Init decay on WD-eligible lanes.
    if (params.adamw_numel > 0U) {
        const Sz n4 = params.adamw_numel / 4U;
        if (n4 > 0U) {
            const int step = std::max(1, ocfg.step_idx);
            const float bc1_inv =
                1.0F / (1.0F - std::pow(ocfg.adam_beta1, static_cast<float>(step)));
            const float bc2_inv =
                1.0F / (1.0F - std::pow(ocfg.adam_beta2, static_cast<float>(step)));
            Sz dw1_n4_beg = 0U;
            Sz dw1_n4_end = 0U;
            Sz dw2_n4_beg = 0U;
            Sz dw2_n4_end = 0U;
            if (params.cfg.enable_event_gru) {
                for (const auto& sl : params.slices) {
                    if (sl.offset < params.muon_numel) {
                        continue;
                    }
                    if (sl.name == "event_gru.dw1_w") {
                        const Sz rel = sl.offset - params.muon_numel;
                        dw1_n4_beg = rel >> 2U;
                        dw1_n4_end = (rel + sl.numel + 3U) >> 2U;
                    } else if (sl.name == "event_gru.dw2_w") {
                        const Sz rel = sl.offset - params.muon_numel;
                        dw2_n4_beg = rel >> 2U;
                        dw2_n4_end = (rel + sl.numel + 3U) >> 2U;
                    }
                }
            }
            V72RegionBAdamWArgs a{};
            a.param_f32 = params.master_f32 + params.muon_numel;
            a.param_bf16_opt = params.weight_bf16 + params.muon_numel;
            a.m_f32 = opt.adam_m_f32;
            a.v_f32 = opt.adam_v_f32;
            a.grad_f32 = params.grad_f32 + params.muon_numel;
            a.init_f32_opt =
                (eff_l2_init_wd > 0.0F) ? (params.init_f32 + params.muon_numel) : nullptr;
            a.nonfinite_dev_opt = opt.nonfinite_dev;
            a.live_mask4_opt = params.adam_live_lane_mask4;
            a.wd_mask4_opt = params.adam_wd_lane_mask4;
            a.v73_mask4_opt = params.adam_v73_lane_mask4;
            a.n4 = n4;
            a.dw1_n4_beg = dw1_n4_beg;
            a.dw1_n4_end = dw1_n4_end;
            a.dw2_n4_beg = dw2_n4_beg;
            a.dw2_n4_end = dw2_n4_end;
            a.lr = ocfg.lr_adamw;
            a.dw_lr_mult = ocfg.event_gru_dw_lr_mult;
            a.v73_lr_mult = v73_lr_mult;
            a.beta1 = ocfg.adam_beta1;
            a.beta2 = ocfg.adam_beta2;
            a.eps = 1.0e-8F;
            a.weight_decay = ocfg.adam_wd;
            a.l2_init_wd = eff_l2_init_wd;
            a.bc1_inv = bc1_inv;
            a.bc2_inv = bc2_inv;
            a.cautious_wd = ocfg.cautious_wd;
            a.cautious_mask = ocfg.cautious_mask;
            const Sz blks_need = (n4 + 255U) / 256U;
            const unsigned int grid =
                static_cast<unsigned int>(blks_need < 256U ? blks_need : 256U);
            v72_region_b_adamw_vec4_kernel<<<grid, 256U, 0U, stream>>>(a);
            ck(cudaGetLastError(), "v72 region-b adamw");
        }
    }
    if (params.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(params, stream);
    }
}

}  // namespace hydra3::v72
