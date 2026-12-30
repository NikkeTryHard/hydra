#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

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
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hydra3/v72/v72_model.hpp"
#include "params_internal.hpp"
#include "params_json.hpp"

namespace hydra3::v72 {

namespace {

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

}  // namespace hydra3::v72
