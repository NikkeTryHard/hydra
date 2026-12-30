#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_corpus.hpp"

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
    FdGuard(FdGuard&&) = delete;
    FdGuard& operator=(FdGuard&&) = delete;

    [[nodiscard]] int get() const noexcept {
        return fd_;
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

constexpr std::size_t kPinnedRingChunkBytes = 64U * 1024U * 1024U;  // 2 x 64 MiB pinned DMA ring

class PinnedRing {
public:
    explicit PinnedRing(std::size_t chunk_bytes, cudaStream_t stream = nullptr)
        : chunk_bytes_(chunk_bytes), stream_(stream) {
        try {
            for (int i = 0; i < 2; ++i) {
                cuda_check(
                    cudaHostAlloc(
                        reinterpret_cast<void**>(&buf_[i]),
                        chunk_bytes_,
                        cudaHostAllocDefault
                    ),
                    "PinnedRing cudaHostAlloc"
                );
                cuda_check(
                    cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming),
                    "PinnedRing cudaEventCreate"
                );
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~PinnedRing() {
        cleanup();
    }

    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;
    PinnedRing(PinnedRing&&) = delete;
    PinnedRing& operator=(PinnedRing&&) = delete;

    [[nodiscard]] std::byte* slot(int i) const noexcept {
        return buf_[i];
    }

    [[nodiscard]] cudaEvent_t ev(int i) const noexcept {
        return ev_[i];
    }

    void mark_dma_pending(int i) noexcept {
        pending_[i] = true;
    }

    void mark_dma_recorded(int i) noexcept {
        pending_[i] = false;
    }

    [[nodiscard]] std::size_t chunk_bytes() const noexcept {
        return chunk_bytes_;
    }

private:
    void cleanup() noexcept {
        if (pending_[0] || pending_[1]) {
            (void)cudaStreamSynchronize(stream_);
            pending_[0] = false;
            pending_[1] = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_[i] != nullptr) {
                (void)cudaEventSynchronize(ev_[i]);
                (void)cudaEventDestroy(ev_[i]);
                ev_[i] = nullptr;
            }
            if (buf_[i] != nullptr) {
                (void)cudaFreeHost(buf_[i]);
                buf_[i] = nullptr;
            }
        }
    }

    std::size_t chunk_bytes_ = 0U;
    cudaStream_t stream_ = nullptr;
    std::byte* buf_[2]{nullptr, nullptr};
    cudaEvent_t ev_[2]{nullptr, nullptr};
    bool pending_[2]{false, false};
};

void pwrite_all(int fd, const void* buf, std::size_t len, std::uint64_t off) {
    const auto* p = static_cast<const std::byte*>(buf);
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("h3corp pwrite failed: ") + std::strerror(errno));
        }
        done += static_cast<std::size_t>(n);
    }
}

void pread_all(int fd, void* buf, std::size_t len, std::uint64_t off) {
    auto* p = static_cast<std::byte*>(buf);
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("h3corp pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("h3corp unexpected EOF");
        }
        done += static_cast<std::size_t>(n);
    }
}

}  // namespace

void write_h3corp_from_gpu(
    const std::filesystem::path& path,
    const H3CorpGpuViews& d_views,
    std::uint64_t num_decisions,
    std::uint64_t num_candidates,
    std::span<const H3CorpGameRecord> games,
    cudaStream_t stream
) {
    H3CorpHeader hdr{};
    const std::uint64_t total_size =
        layout_h3corp_header(hdr, num_decisions, num_candidates, games.size());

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
        if (::ftruncate(fd.get(), static_cast<off_t>(total_size)) != 0) {
            throw std::runtime_error(
                std::string("h3corp ftruncate failed: ") + std::strerror(errno)
            );
        }

        PinnedRing ring(kPinnedRingChunkBytes, stream);
        std::uint32_t payload_crc = 0U;

        auto stream_d2h_section = [&](const void* d_src,
                                      std::uint64_t file_off,
                                      std::size_t total_bytes,
                                      std::vector<std::uint8_t>* capture_host) {
            if (total_bytes == 0U) {
                return;
            }
            if (capture_host != nullptr) {
                capture_host->resize(total_bytes);
            }
            const auto* src_bytes = static_cast<const std::byte*>(d_src);
            const std::size_t chunk_cap = ring.chunk_bytes();
            std::size_t issued = 0U;
            std::size_t written = 0U;
            int slot = 0;

            // Prime first slot
            const std::size_t first_len = std::min(chunk_cap, total_bytes);
            cuda_check(
                cudaMemcpyAsync(ring.slot(0), src_bytes, first_len, cudaMemcpyDeviceToHost, stream),
                "h3corp D2H prime"
            );
            ring.mark_dma_pending(0);
            cuda_check(cudaEventRecord(ring.ev(0), stream), "h3corp D2H event");
            ring.mark_dma_recorded(0);
            issued = first_len;

            std::size_t cur_len = first_len;
            while (written < total_bytes) {
                const int next_slot = slot ^ 1;
                const std::size_t next_len =
                    (issued < total_bytes) ? std::min(chunk_cap, total_bytes - issued) : 0U;
                if (next_len > 0U) {
                    cuda_check(
                        cudaMemcpyAsync(
                            ring.slot(next_slot),
                            src_bytes + issued,
                            next_len,
                            cudaMemcpyDeviceToHost,
                            stream
                        ),
                        "h3corp D2H next"
                    );
                    ring.mark_dma_pending(next_slot);
                    cuda_check(cudaEventRecord(ring.ev(next_slot), stream), "h3corp D2H next ev");
                    ring.mark_dma_recorded(next_slot);
                    issued += next_len;
                }

                cuda_check(cudaEventSynchronize(ring.ev(slot)), "h3corp D2H wait");
                payload_crc = crc32c_update(payload_crc, ring.slot(slot), cur_len);
                if (capture_host != nullptr) {
                    std::memcpy(capture_host->data() + written, ring.slot(slot), cur_len);
                }
                pwrite_all(fd.get(), ring.slot(slot), cur_len, file_off + written);
                written += cur_len;
                slot = next_slot;
                cur_len = next_len;
            }
        };

        const std::size_t D = static_cast<std::size_t>(num_decisions);
        const std::size_t R = static_cast<std::size_t>(num_candidates);
        std::vector<std::uint8_t> h_legal;
        stream_d2h_section(
            d_views.tokens,
            hdr.off_tokens,
            D * static_cast<std::size_t>(kTokenCount * kTokenWidth) * 2U,
            nullptr
        );
        stream_d2h_section(
            d_views.desc_i8,
            hdr.off_desc,
            R * static_cast<std::size_t>(kActionWidth),
            nullptr
        );
        stream_d2h_section(d_views.offsets, hdr.off_offsets, D * sizeof(std::uint32_t), nullptr);
        stream_d2h_section(d_views.legal_count, hdr.off_legal, D, &h_legal);
        stream_d2h_section(d_views.chosen_idx, hdr.off_chosen, D, nullptr);
        stream_d2h_section(d_views.seat, hdr.off_seat, D, nullptr);
        stream_d2h_section(d_views.slot, hdr.off_slot, D * sizeof(std::uint16_t), nullptr);
        stream_d2h_section(d_views.target, hdr.off_target, D * sizeof(float), nullptr);

        std::vector<std::uint8_t> forced_bits((D + 7U) / 8U, 0U);
        for (std::size_t d = 0U; d < D; ++d) {
            if (h_legal[d] == 1U) {
                forced_bits[d >> 3U] |= static_cast<std::uint8_t>(1U << (d & 7U));
            }
        }
        if (!forced_bits.empty()) {
            payload_crc = crc32c_update(payload_crc, forced_bits.data(), forced_bits.size());
            pwrite_all(fd.get(), forced_bits.data(), forced_bits.size(), hdr.off_forced);
        }
        if (!games.empty()) {
            const std::size_t gbytes = games.size() * sizeof(H3CorpGameRecord);
            payload_crc = crc32c_update(payload_crc, games.data(), gbytes);
            pwrite_all(fd.get(), games.data(), gbytes, hdr.off_games);
        }

        hdr.payload_crc32c = payload_crc;
        hdr.header_crc32c = compute_h3corp_header_crc(hdr);
        pwrite_all(fd.get(), &hdr, sizeof(hdr), 0U);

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

void read_h3corp_to_gpu(
    const std::filesystem::path& path,
    GpuArena& dst_arena,
    H3CorpGpuViews& out_views,
    std::vector<std::uint8_t>* out_h_legal_count,
    std::vector<H3CorpGameRecord>* out_games,
    H3CorpHeader* out_header,
    cudaStream_t stream,
    bool verify_crc,
    bool skip_aux_gpu
) {
    FdGuard fd(::open(path.c_str(), O_RDONLY));
    if (fd.get() < 0) {
        throw std::runtime_error("open failed for " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed for " + path.string() + ": " + std::strerror(errno));
    }

    if (st.st_size < static_cast<off_t>(sizeof(H3CorpHeader))) {
        throw std::runtime_error("h3corp file smaller than header");
    }
    H3CorpHeader hdr{};
    pread_all(fd.get(), &hdr, sizeof(hdr), 0U);
    validate_h3corp_header(hdr, static_cast<std::uint64_t>(st.st_size));

    const std::size_t D = static_cast<std::size_t>(hdr.num_decisions);
    const std::size_t R = static_cast<std::size_t>(hdr.num_candidates);
    const std::size_t G = static_cast<std::size_t>(hdr.num_games);
    const std::size_t tok_elems = D * static_cast<std::size_t>(kTokenCount * kTokenWidth);
    const std::size_t desc_elems = R * static_cast<std::size_t>(kActionWidth);

    ArenaPlanner p;
    const std::size_t o_tok = p.reserve<std::uint16_t>(std::max<std::size_t>(tok_elems, 1U));
    const std::size_t o_desc = p.reserve<std::int8_t>(std::max<std::size_t>(desc_elems, 1U));
    const std::size_t o_off = p.reserve<std::uint32_t>(std::max<std::size_t>(D, 1U));
    const std::size_t o_lc = p.reserve<std::uint8_t>(std::max<std::size_t>(D, 1U));
    const std::size_t o_ch = p.reserve<std::uint8_t>(std::max<std::size_t>(D, 1U));
    const std::size_t o_seat =
        skip_aux_gpu ? 0U : p.reserve<std::uint8_t>(std::max<std::size_t>(D, 1U));
    const std::size_t o_slot =
        skip_aux_gpu ? 0U : p.reserve<std::uint16_t>(std::max<std::size_t>(D, 1U));
    const std::size_t o_tgt = skip_aux_gpu ? 0U : p.reserve<float>(std::max<std::size_t>(D, 1U));

    dst_arena.allocate(p.total_bytes(256U));
    out_views.tokens = dst_arena.at<std::uint16_t>(o_tok);
    out_views.desc_i8 = dst_arena.at<std::int8_t>(o_desc);
    out_views.offsets = dst_arena.at<std::uint32_t>(o_off);
    out_views.legal_count = dst_arena.at<std::uint8_t>(o_lc);
    out_views.chosen_idx = dst_arena.at<std::uint8_t>(o_ch);
    out_views.seat = skip_aux_gpu ? nullptr : dst_arena.at<std::uint8_t>(o_seat);
    out_views.slot = skip_aux_gpu ? nullptr : dst_arena.at<std::uint16_t>(o_slot);
    out_views.target = skip_aux_gpu ? nullptr : dst_arena.at<float>(o_tgt);

    PinnedRing ring(kPinnedRingChunkBytes, stream);
    std::uint32_t payload_crc = 0U;

    auto stream_h2d_section = [&](void* d_dst,
                                  std::uint64_t file_off,
                                  std::size_t total_bytes,
                                  std::vector<std::uint8_t>* capture_host) {
        if (total_bytes == 0U) {
            return;
        }
        if (capture_host != nullptr) {
            capture_host->resize(total_bytes);
        }
        auto* dst_bytes = static_cast<std::byte*>(d_dst);
        const std::size_t chunk_cap = ring.chunk_bytes();
        std::size_t done = 0U;
        int slot = 0;
        bool slot_busy[2]{false, false};

        while (done < total_bytes) {
            if (slot_busy[slot]) {
                cuda_check(cudaEventSynchronize(ring.ev(slot)), "h3corp H2D wait slot");
                slot_busy[slot] = false;
            }
            const std::size_t len = std::min(chunk_cap, total_bytes - done);
            pread_all(fd.get(), ring.slot(slot), len, file_off + done);
            if (verify_crc) {
                payload_crc = crc32c_update(payload_crc, ring.slot(slot), len);
            }
            if (capture_host != nullptr) {
                std::memcpy(capture_host->data() + done, ring.slot(slot), len);
            }
            cuda_check(
                cudaMemcpyAsync(
                    dst_bytes + done,
                    ring.slot(slot),
                    len,
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "h3corp H2D copy"
            );
            ring.mark_dma_pending(slot);
            cuda_check(cudaEventRecord(ring.ev(slot), stream), "h3corp H2D ev");
            ring.mark_dma_recorded(slot);
            slot_busy[slot] = true;
            done += len;
            slot ^= 1;
        }
        for (int i = 0; i < 2; ++i) {
            if (slot_busy[i]) {
                cuda_check(cudaEventSynchronize(ring.ev(i)), "h3corp H2D drain");
            }
        }
    };

    auto hash_only_section = [&](std::uint64_t file_off, std::size_t total_bytes) {
        if (!verify_crc || total_bytes == 0U) {
            return;
        }
        const std::size_t chunk_cap = ring.chunk_bytes();
        std::size_t done = 0U;
        while (done < total_bytes) {
            const std::size_t len = std::min(chunk_cap, total_bytes - done);
            pread_all(fd.get(), ring.slot(0), len, file_off + done);
            payload_crc = crc32c_update(payload_crc, ring.slot(0), len);
            done += len;
        }
    };

    stream_h2d_section(out_views.tokens, hdr.off_tokens, tok_elems * 2U, nullptr);
    stream_h2d_section(out_views.desc_i8, hdr.off_desc, desc_elems, nullptr);
    stream_h2d_section(out_views.offsets, hdr.off_offsets, D * sizeof(std::uint32_t), nullptr);
    stream_h2d_section(out_views.legal_count, hdr.off_legal, D, out_h_legal_count);
    stream_h2d_section(out_views.chosen_idx, hdr.off_chosen, D, nullptr);
    if (skip_aux_gpu) {
        hash_only_section(hdr.off_seat, D);
        hash_only_section(hdr.off_slot, D * sizeof(std::uint16_t));
        hash_only_section(hdr.off_target, D * sizeof(float));
    } else {
        stream_h2d_section(out_views.seat, hdr.off_seat, D, nullptr);
        stream_h2d_section(out_views.slot, hdr.off_slot, D * sizeof(std::uint16_t), nullptr);
        stream_h2d_section(out_views.target, hdr.off_target, D * sizeof(float), nullptr);
    }

    const std::size_t forced_bytes = (D + 7U) / 8U;
    if (verify_crc && forced_bytes > 0U) {
        std::vector<std::uint8_t> forced_bits(forced_bytes);
        pread_all(fd.get(), forced_bits.data(), forced_bytes, hdr.off_forced);
        payload_crc = crc32c_update(payload_crc, forced_bits.data(), forced_bytes);
    }
    std::vector<H3CorpGameRecord> games_local(G);
    if (G > 0U) {
        const std::size_t gbytes = G * sizeof(H3CorpGameRecord);
        pread_all(fd.get(), games_local.data(), gbytes, hdr.off_games);
        if (verify_crc) {
            payload_crc = crc32c_update(payload_crc, games_local.data(), gbytes);
        }
    }
    fd.reset();

    if (verify_crc && payload_crc != hdr.payload_crc32c) {
        throw std::runtime_error("h3corp payload CRC32C mismatch on GPU read");
    }
    if (out_games != nullptr) {
        *out_games = std::move(games_local);
    }
    if (out_header != nullptr) {
        *out_header = hdr;
    }
}

}  // namespace hydra3
