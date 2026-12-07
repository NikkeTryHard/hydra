#include "hydra3/build_info.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hydra3 {

namespace detail {

extern const char* const kGitSha;
extern const char* const kGitBranch;
extern const bool kGitDirty;
extern const char* const kGitDiffSha256;
extern const char* const kBuildType;
extern const char* const kCudaArchs;

}  // namespace detail

namespace {

constexpr std::array<std::uint32_t, 8U> kSha256Init = {
    0x6a09e667U,
    0xbb67ae85U,
    0x3c6ef372U,
    0xa54ff53aU,
    0x510e527fU,
    0x9b05688cU,
    0x1f83d9abU,
    0x5be0cd19U,
};

constexpr std::array<std::uint32_t, 64U> kSha256K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};

// Pure host RFC-6234 streaming SHA-256 implementation (zero external deps).
class Sha256Hasher {
public:
    void update(const std::uint8_t* data, std::size_t len) noexcept {
        if (len == 0U || data == nullptr) {
            return;
        }
        total_bytes_ += static_cast<std::uint64_t>(len);
        std::size_t off = 0U;
        if (buf_len_ > 0U) {
            const std::size_t take = (len < (64U - buf_len_)) ? len : (64U - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64U) {
                compress(buf_.data());
                buf_len_ = 0U;
            }
        }
        while (off + 64U <= len) {
            compress(data + off);
            off += 64U;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_.data(), data + off, buf_len_);
        }
    }

    [[nodiscard]] std::string final_hex() {
        const std::uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 56U) {
            if (buf_len_ < 64U) {
                std::memset(buf_.data() + buf_len_, 0, 64U - buf_len_);
            }
            compress(buf_.data());
            buf_len_ = 0U;
        }
        if (buf_len_ < 56U) {
            std::memset(buf_.data() + buf_len_, 0, 56U - buf_len_);
        }
        for (std::size_t i = 0U; i < 8U; ++i) {
            buf_[56U + i] = static_cast<std::uint8_t>(
                (total_bits >> static_cast<unsigned>((7U - i) * 8U)) & 0xFFULL
            );
        }
        compress(buf_.data());

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64U);
        for (const std::uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(word >> static_cast<unsigned>(shift)) & 0xFU]);
            }
        }
        return out;
    }

private:
    void compress(const std::uint8_t* block) noexcept {
        std::array<std::uint32_t, 64U> w{};
        for (std::size_t i = 0U; i < 16U; ++i) {
            const std::size_t j = i * 4U;
            w[i] = (static_cast<std::uint32_t>(block[j]) << 24U) |
                (static_cast<std::uint32_t>(block[j + 1U]) << 16U) |
                (static_cast<std::uint32_t>(block[j + 2U]) << 8U) |
                static_cast<std::uint32_t>(block[j + 3U]);
        }
        for (std::size_t i = 16U; i < 64U; ++i) {
            const std::uint32_t s0 =
                std::rotr(w[i - 15U], 7) ^ std::rotr(w[i - 15U], 18) ^ (w[i - 15U] >> 3U);
            const std::uint32_t s1 =
                std::rotr(w[i - 2U], 17) ^ std::rotr(w[i - 2U], 19) ^ (w[i - 2U] >> 10U);
            w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
        }
        std::array<std::uint32_t, 8U> v = state_;
        for (std::size_t i = 0U; i < 64U; ++i) {
            const std::uint32_t s1 = std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25);
            const std::uint32_t ch = (v[4] & v[5]) ^ ((~v[4]) & v[6]);
            const std::uint32_t t1 = v[7] + s1 + ch + kSha256K[i] + w[i];
            const std::uint32_t s0 = std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22);
            const std::uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const std::uint32_t t2 = s0 + maj;
            v[7] = v[6];
            v[6] = v[5];
            v[5] = v[4];
            v[4] = v[3] + t1;
            v[3] = v[2];
            v[2] = v[1];
            v[1] = v[0];
            v[0] = t1 + t2;
        }
        for (std::size_t i = 0U; i < 8U; ++i) {
            state_[i] += v[i];
        }
    }

    std::array<std::uint32_t, 8U> state_ = kSha256Init;
    std::array<std::uint8_t, 64U> buf_{};
    std::size_t buf_len_ = 0U;
    std::uint64_t total_bytes_ = 0ULL;
};

[[nodiscard]] std::string json_quote(const char* raw) {
    static constexpr std::string_view kEsc = "\"\\\b\f\n\r\t";
    static constexpr std::string_view kCode = "\"\\bfnrt";
    const std::string_view s = (raw != nullptr) ? std::string_view(raw) : std::string_view{};
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (const char ch : s) {
        if (const std::size_t pos = kEsc.find(ch); pos != std::string_view::npos) {
            out.push_back('\\');
            out.push_back(kCode[pos]);
        } else if (const auto uc = static_cast<unsigned char>(ch); uc < 0x20U) {
            out += std::format("\\u{:04x}", static_cast<unsigned>(uc));
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace

const BuildInfo& get_build_info() noexcept {
    static const BuildInfo kInfo{
        detail::kGitSha,
        detail::kGitBranch,
        detail::kGitDirty,
        detail::kGitDiffSha256,
        detail::kBuildType,
        detail::kCudaArchs,
    };
    return kInfo;
}

std::string compute_sha256_bytes(std::span<const std::byte> data) {
    Sha256Hasher hasher;
    if (!data.empty()) {
        hasher.update(reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
    }
    return hasher.final_hex();
}

std::string compute_file_sha256(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || std::filesystem::is_directory(path, ec)) {
        return {};
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return {};
    }
    std::array<char, 65536U> buf{};
    Sha256Hasher hasher;
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            hasher.update(
                reinterpret_cast<const std::uint8_t*>(buf.data()),
                static_cast<std::size_t>(got)
            );
        }
        if (in.bad()) {
            throw std::runtime_error("I/O error while hashing file: " + path.string());
        }
    }
    if (!in.eof()) {
        throw std::runtime_error("unexpected read error while hashing file: " + path.string());
    }
    return hasher.final_hex();
}

const std::string& compute_self_binary_sha256() {
    static const std::string kSelfSha256 = compute_file_sha256("/proc/self/exe");
    return kSelfSha256;
}

std::string format_build_info_json() {
    const BuildInfo& bi = get_build_info();
    const std::string& bin_sha = compute_self_binary_sha256();
    return std::format(
        R"({{"git_sha":{},"git_branch":{},"git_dirty":{},"git_diff_sha256":{},"binary_sha256":{},"build_type":{},"cuda_archs":{}}})",
        json_quote(bi.git_sha),
        json_quote(bi.git_branch),
        bi.git_dirty ? "true" : "false",
        json_quote(bi.git_diff_sha256),
        json_quote(bin_sha.c_str()),
        json_quote(bi.build_type),
        json_quote(bi.cuda_archs)
    );
}

}  // namespace hydra3
