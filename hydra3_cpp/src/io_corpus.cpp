#include "hydra3/io_corpus.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace hydra3 {

namespace {

class FdGuard {
public:
    FdGuard() noexcept = default;

    explicit FdGuard(int fd) noexcept : fd_(fd) {}

    ~FdGuard() {
        reset();
    }

    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;

    FdGuard(FdGuard&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

    FdGuard& operator=(FdGuard&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }

    [[nodiscard]] int get() const noexcept {
        return fd_;
    }

    [[nodiscard]] int release() noexcept {
        return std::exchange(fd_, -1);
    }

    void reset(int new_fd = -1) noexcept {
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
        fd_ = new_fd;
    }

    [[nodiscard]] int close_checked() noexcept {
        if (fd_ < 0) {
            return 0;
        }
        const int fd = std::exchange(fd_, -1);
        return ::close(fd);
    }

private:
    int fd_ = -1;
};

constexpr std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t align) noexcept {
    return (value + (align - 1U)) & ~(align - 1U);
}

#if !(defined(__SSE4_2__) && defined(__x86_64__))
const std::array<std::uint32_t, 256>& crc32c_table() noexcept {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        constexpr std::uint32_t kPoly = 0x82F63B78U;
        for (std::uint32_t i = 0; i < 256U; ++i) {
            std::uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = ((c & 1U) != 0U) ? ((c >> 1U) ^ kPoly) : (c >> 1U);
            }
            t[i] = c;
        }
        return t;
    }();
    return table;
}
#endif

void write_all_fd(int fd, const void* buf, std::size_t len) {
    const auto* p = static_cast<const std::byte*>(buf);
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("h3corp write failed: ") + std::strerror(errno));
        }
        done += static_cast<std::size_t>(n);
    }
}

void write_zeros_fd(int fd, std::size_t len) {
    static constexpr std::array<std::byte, 4096> kZero{};
    while (len > 0U) {
        const std::size_t chunk = std::min(len, kZero.size());
        write_all_fd(fd, kZero.data(), chunk);
        len -= chunk;
    }
}

void read_all_at(int fd, void* buf, std::size_t len, std::uint64_t offset) {
    auto* p = static_cast<std::byte*>(buf);
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("h3corp pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("unexpected EOF reading h3corp file");
        }
        done += static_cast<std::size_t>(n);
    }
}

}  // namespace

std::uint32_t crc32c_update(std::uint32_t crc, const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint32_t c = ~crc;
#if defined(__SSE4_2__) && defined(__x86_64__)
    while (len >= 8U) {
        std::uint64_t word = 0U;
        std::memcpy(&word, p, sizeof(word));
        c = static_cast<std::uint32_t>(_mm_crc32_u64(c, word));
        p += 8U;
        len -= 8U;
    }
    while (len > 0U) {
        c = _mm_crc32_u8(c, *p++);
        --len;
    }
#else
    const auto& tbl = crc32c_table();
    for (std::size_t i = 0U; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFU] ^ (c >> 8U);
    }
#endif
    return ~c;
}

std::uint32_t compute_h3corp_header_crc(const H3CorpHeader& hdr) noexcept {
    static_assert(offsetof(H3CorpHeader, header_crc32c) == 120U);
    return crc32c_update(0U, &hdr, offsetof(H3CorpHeader, header_crc32c));
}

std::uint64_t layout_h3corp_header(
    H3CorpHeader& hdr,
    std::uint64_t num_decisions,
    std::uint64_t num_candidates,
    std::uint64_t num_games
) noexcept {
    std::memcpy(hdr.magic, kH3CorpMagic.data(), kH3CorpMagic.size());
    hdr.version = kH3CorpVersion;
    hdr.wire = static_cast<std::uint32_t>(kWireVersion);
    hdr.num_decisions = num_decisions;
    hdr.num_candidates = num_candidates;
    hdr.num_games = num_games;

    const std::uint64_t tok_bytes =
        num_decisions * static_cast<std::uint64_t>(kTokenCount * kTokenWidth) * 2U;
    const std::uint64_t desc_bytes = num_candidates * static_cast<std::uint64_t>(kActionWidth);
    const std::uint64_t off_bytes = num_decisions * sizeof(std::uint32_t);
    const std::uint64_t u8_bytes = num_decisions;
    const std::uint64_t u16_bytes = num_decisions * sizeof(std::uint16_t);
    const std::uint64_t f32_bytes = num_decisions * sizeof(float);
    const std::uint64_t forced_bytes = (num_decisions + 7U) / 8U;
    const std::uint64_t games_bytes = num_games * sizeof(H3CorpGameRecord);

    std::uint64_t cur = align_up_u64(sizeof(H3CorpHeader), kH3CorpAlign);
    hdr.off_tokens = cur;
    cur = align_up_u64(cur + tok_bytes, kH3CorpAlign);
    hdr.off_desc = cur;
    cur = align_up_u64(cur + desc_bytes, kH3CorpAlign);
    hdr.off_offsets = cur;
    cur = align_up_u64(cur + off_bytes, kH3CorpAlign);
    hdr.off_legal = cur;
    cur = align_up_u64(cur + u8_bytes, kH3CorpAlign);
    hdr.off_chosen = cur;
    cur = align_up_u64(cur + u8_bytes, kH3CorpAlign);
    hdr.off_seat = cur;
    cur = align_up_u64(cur + u8_bytes, kH3CorpAlign);
    hdr.off_slot = cur;
    cur = align_up_u64(cur + u16_bytes, kH3CorpAlign);
    hdr.off_target = cur;
    cur = align_up_u64(cur + f32_bytes, kH3CorpAlign);
    hdr.off_forced = cur;
    cur = align_up_u64(cur + forced_bytes, kH3CorpAlign);
    hdr.off_games = cur;
    cur = align_up_u64(cur + games_bytes, kH3CorpAlign);
    return cur;
}

void validate_h3corp_header(const H3CorpHeader& hdr, std::uint64_t file_size) {
    if (std::memcmp(hdr.magic, kH3CorpMagic.data(), kH3CorpMagic.size()) != 0) {
        throw std::runtime_error("h3corp invalid magic");
    }
    if (hdr.version != kH3CorpVersion) {
        throw std::runtime_error("h3corp unsupported version");
    }
    if (hdr.wire != static_cast<std::uint32_t>(kWireVersion)) {
        throw std::runtime_error("h3corp incompatible wire version");
    }
    if (hdr.header_crc32c != compute_h3corp_header_crc(hdr)) {
        throw std::runtime_error("h3corp header CRC32C mismatch");
    }
    H3CorpHeader expected{};
    const std::uint64_t expected_size =
        layout_h3corp_header(expected, hdr.num_decisions, hdr.num_candidates, hdr.num_games);
    if (hdr.off_tokens != expected.off_tokens || hdr.off_desc != expected.off_desc ||
        hdr.off_offsets != expected.off_offsets || hdr.off_legal != expected.off_legal ||
        hdr.off_chosen != expected.off_chosen || hdr.off_seat != expected.off_seat ||
        hdr.off_slot != expected.off_slot || hdr.off_target != expected.off_target ||
        hdr.off_forced != expected.off_forced || hdr.off_games != expected.off_games) {
        throw std::runtime_error("h3corp section layout mismatch");
    }
    if (file_size != expected_size) {
        throw std::runtime_error("h3corp file size mismatch");
    }
}

void write_h3corp_atomic(const std::filesystem::path& path, const H3CorpHostData& data) {
    const std::uint64_t D = data.num_decisions;
    const std::uint64_t R = data.num_candidates;
    const std::uint64_t G = data.games.size();
    const std::size_t tok_elems =
        static_cast<std::size_t>(D) * static_cast<std::size_t>(kTokenCount * kTokenWidth);
    const std::size_t desc_elems =
        static_cast<std::size_t>(R) * static_cast<std::size_t>(kActionWidth);
    if (data.tokens.size() != tok_elems || data.desc_i8.size() != desc_elems ||
        data.offsets.size() != D || data.legal.size() != D || data.chosen.size() != D ||
        data.seat.size() != D || data.slot.size() != D || data.target.size() != D) {
        throw std::invalid_argument("write_h3corp_atomic buffer size mismatch");
    }

    std::vector<std::uint8_t> forced_bits = data.forced_bits;
    const auto forced_bytes = static_cast<std::size_t>((D + 7U) / 8U);
    if (forced_bits.size() != forced_bytes) {
        forced_bits.assign(forced_bytes, 0U);
        for (std::size_t d = 0U; d < D; ++d) {
            if (data.legal[d] == 1U) {
                forced_bits[d >> 3U] |= static_cast<std::uint8_t>(1U << (d & 7U));
            }
        }
    }

    H3CorpHeader hdr{};
    const std::uint64_t total_size = layout_h3corp_header(hdr, D, R, G);

    std::uint32_t payload_crc = 0U;
    auto update_sec = [&](const void* ptr, std::size_t nbytes) {
        if (nbytes > 0U) {
            payload_crc = crc32c_update(payload_crc, ptr, nbytes);
        }
    };
    update_sec(data.tokens.data(), data.tokens.size() * sizeof(std::uint16_t));
    update_sec(data.desc_i8.data(), data.desc_i8.size() * sizeof(std::int8_t));
    update_sec(data.offsets.data(), data.offsets.size() * sizeof(std::uint32_t));
    update_sec(data.legal.data(), data.legal.size());
    update_sec(data.chosen.data(), data.chosen.size());
    update_sec(data.seat.data(), data.seat.size());
    update_sec(data.slot.data(), data.slot.size() * sizeof(std::uint16_t));
    update_sec(data.target.data(), data.target.size() * sizeof(float));
    update_sec(forced_bits.data(), forced_bits.size());
    update_sec(data.games.data(), data.games.size() * sizeof(H3CorpGameRecord));

    hdr.payload_crc32c = payload_crc;
    hdr.header_crc32c = compute_h3corp_header_crc(hdr);

    const std::filesystem::path parent =
        path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    std::filesystem::create_directories(parent);
    std::string tmpl = (parent / ("." + path.filename().string() + ".XXXXXX")).string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    FdGuard fd(::mkstemp(tmpl_buf.data()));
    if (fd.get() < 0) {
        throw std::runtime_error(std::string("h3corp mkstemp failed: ") + std::strerror(errno));
    }
    const std::filesystem::path tmp_path(tmpl_buf.data());

    try {
        std::uint64_t pos = 0U;
        auto write_padded = [&](std::uint64_t target_off, const void* ptr, std::size_t nbytes) {
            if (target_off > pos) {
                write_zeros_fd(fd.get(), static_cast<std::size_t>(target_off - pos));
                pos = target_off;
            }
            if (nbytes > 0U) {
                write_all_fd(fd.get(), ptr, nbytes);
                pos += nbytes;
            }
        };
        write_all_fd(fd.get(), &hdr, sizeof(hdr));
        pos = sizeof(hdr);
        write_padded(
            hdr.off_tokens,
            data.tokens.data(),
            data.tokens.size() * sizeof(std::uint16_t)
        );
        write_padded(hdr.off_desc, data.desc_i8.data(), data.desc_i8.size() * sizeof(std::int8_t));
        write_padded(
            hdr.off_offsets,
            data.offsets.data(),
            data.offsets.size() * sizeof(std::uint32_t)
        );
        write_padded(hdr.off_legal, data.legal.data(), data.legal.size());
        write_padded(hdr.off_chosen, data.chosen.data(), data.chosen.size());
        write_padded(hdr.off_seat, data.seat.data(), data.seat.size());
        write_padded(hdr.off_slot, data.slot.data(), data.slot.size() * sizeof(std::uint16_t));
        write_padded(hdr.off_target, data.target.data(), data.target.size() * sizeof(float));
        write_padded(hdr.off_forced, forced_bits.data(), forced_bits.size());
        write_padded(
            hdr.off_games,
            data.games.data(),
            data.games.size() * sizeof(H3CorpGameRecord)
        );
        if (total_size > pos) {
            write_zeros_fd(fd.get(), static_cast<std::size_t>(total_size - pos));
        }

        if (::fsync(fd.get()) != 0) {
            throw std::runtime_error(std::string("h3corp fsync failed: ") + std::strerror(errno));
        }
        if (fd.close_checked() != 0) {
            throw std::runtime_error(std::string("h3corp close failed: ") + std::strerror(errno));
        }
        if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(std::string("h3corp rename failed: ") + std::strerror(errno));
        }
        FdGuard dir_fd(::open(parent.c_str(), O_RDONLY | O_DIRECTORY));
        if (dir_fd.get() >= 0) {
            const int drc = ::fsync(dir_fd.get());
            const int err = errno;
            dir_fd.reset();
            if (drc != 0) {
                throw std::runtime_error(
                    std::string("h3corp dir fsync failed: ") + std::strerror(err)
                );
            }
        }
    } catch (...) {
        fd.reset();
        ::unlink(tmp_path.c_str());
        throw;
    }
}

H3CorpHeader read_h3corp_header(const std::filesystem::path& path) {
    FdGuard fd(::open(path.c_str(), O_RDONLY));
    if (fd.get() < 0) {
        throw std::runtime_error("open failed for " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed for " + path.string() + ": " + std::strerror(errno));
    }
    if (std::cmp_less(st.st_size, sizeof(H3CorpHeader))) {
        throw std::runtime_error("h3corp file smaller than header: " + path.string());
    }
    H3CorpHeader hdr{};
    read_all_at(fd.get(), &hdr, sizeof(hdr), 0U);
    fd.reset();
    validate_h3corp_header(hdr, static_cast<std::uint64_t>(st.st_size));
    return hdr;
}

H3CorpHostData read_h3corp_host(const std::filesystem::path& path, bool verify_crc) {
    FdGuard fd(::open(path.c_str(), O_RDONLY));
    if (fd.get() < 0) {
        throw std::runtime_error("open failed for " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed for " + path.string() + ": " + std::strerror(errno));
    }
    if (std::cmp_less(st.st_size, sizeof(H3CorpHeader))) {
        throw std::runtime_error("h3corp file smaller than header");
    }
    H3CorpHeader hdr{};
    read_all_at(fd.get(), &hdr, sizeof(hdr), 0U);
    validate_h3corp_header(hdr, static_cast<std::uint64_t>(st.st_size));

    H3CorpHostData out{};
    const auto D = static_cast<std::size_t>(hdr.num_decisions);
    const auto R = static_cast<std::size_t>(hdr.num_candidates);
    const auto G = static_cast<std::size_t>(hdr.num_games);
    out.num_decisions = hdr.num_decisions;
    out.num_candidates = hdr.num_candidates;
    out.tokens.resize(D * static_cast<std::size_t>(kTokenCount * kTokenWidth));
    out.desc_i8.resize(R * static_cast<std::size_t>(kActionWidth));
    out.offsets.resize(D);
    out.legal.resize(D);
    out.chosen.resize(D);
    out.seat.resize(D);
    out.slot.resize(D);
    out.target.resize(D);
    out.forced_bits.resize((D + 7U) / 8U);
    out.games.resize(G);

    auto read_sec = [&](std::uint64_t off, void* ptr, std::size_t nbytes, std::uint32_t& crc_acc) {
        if (nbytes > 0U) {
            read_all_at(fd.get(), ptr, nbytes, off);
            if (verify_crc) {
                crc_acc = crc32c_update(crc_acc, ptr, nbytes);
            }
        }
    };
    std::uint32_t crc = 0U;
    read_sec(hdr.off_tokens, out.tokens.data(), out.tokens.size() * sizeof(std::uint16_t), crc);
    read_sec(hdr.off_desc, out.desc_i8.data(), out.desc_i8.size() * sizeof(std::int8_t), crc);
    read_sec(hdr.off_offsets, out.offsets.data(), out.offsets.size() * sizeof(std::uint32_t), crc);
    read_sec(hdr.off_legal, out.legal.data(), out.legal.size(), crc);
    read_sec(hdr.off_chosen, out.chosen.data(), out.chosen.size(), crc);
    read_sec(hdr.off_seat, out.seat.data(), out.seat.size(), crc);
    read_sec(hdr.off_slot, out.slot.data(), out.slot.size() * sizeof(std::uint16_t), crc);
    read_sec(hdr.off_target, out.target.data(), out.target.size() * sizeof(float), crc);
    read_sec(hdr.off_forced, out.forced_bits.data(), out.forced_bits.size(), crc);
    read_sec(hdr.off_games, out.games.data(), out.games.size() * sizeof(H3CorpGameRecord), crc);

    fd.reset();
    if (verify_crc && crc != hdr.payload_crc32c) {
        throw std::runtime_error("h3corp payload CRC32C mismatch");
    }
    return out;
}

}  // namespace hydra3
