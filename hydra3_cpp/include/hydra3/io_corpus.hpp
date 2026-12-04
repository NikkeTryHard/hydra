#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "hydra3/config.hpp"

struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace hydra3 {

class GpuArena;

inline constexpr std::array<char, 8> kH3CorpMagic{'H', '3', 'C', 'O', 'R', 'P', '0', '1'};
inline constexpr std::uint32_t kH3CorpVersion = 2U;
inline constexpr std::size_t kH3CorpAlign = 64U;

struct H3CorpGameRecord {
    std::uint64_t seed = 0U;
    std::int32_t scores[4]{0, 0, 0, 0};
    std::uint8_t ranks[4]{1, 2, 3, 4};
    std::uint32_t pad = 0U;
};

static_assert(sizeof(H3CorpGameRecord) == 32U);

struct H3CorpHeader {
    char magic[8]{'H', '3', 'C', 'O', 'R', 'P', '0', '1'};
    std::uint32_t version = kH3CorpVersion;
    std::uint32_t wire = static_cast<std::uint32_t>(kWireVersion);
    std::uint64_t num_decisions = 0U;
    std::uint64_t num_candidates = 0U;
    std::uint64_t num_games = 0U;
    std::uint64_t off_tokens = 0U;
    std::uint64_t off_desc = 0U;
    std::uint64_t off_offsets = 0U;
    std::uint64_t off_legal = 0U;
    std::uint64_t off_chosen = 0U;
    std::uint64_t off_seat = 0U;
    std::uint64_t off_slot = 0U;
    std::uint64_t off_target = 0U;
    std::uint64_t off_forced = 0U;
    std::uint64_t off_games = 0U;
    std::uint32_t header_crc32c = 0U;
    std::uint32_t payload_crc32c = 0U;
};

static_assert(sizeof(H3CorpHeader) == 128U);

// Incremental Castagnoli CRC32C (hardware SSE4.2 when available, table fallback otherwise).
[[nodiscard]] std::uint32_t crc32c_update(
    std::uint32_t crc,
    const void* data,
    std::size_t len
) noexcept;
[[nodiscard]] std::uint32_t compute_h3corp_header_crc(const H3CorpHeader& hdr) noexcept;

// Compute 64B-aligned section offsets for a corpus of (D, R, G) and return total file size.
[[nodiscard]] std::uint64_t layout_h3corp_header(
    H3CorpHeader& hdr,
    std::uint64_t num_decisions,
    std::uint64_t num_candidates,
    std::uint64_t num_games
) noexcept;

// Validate header magic, version, wire, offsets, and header CRC against `file_size`.
void validate_h3corp_header(const H3CorpHeader& hdr, std::uint64_t file_size);

struct H3CorpHostData {
    std::uint64_t num_decisions = 0U;
    std::uint64_t num_candidates = 0U;
    std::vector<std::uint16_t> tokens;  // [D * 39 * 48] BF16 bit patterns
    std::vector<std::int8_t> desc_i8;  // [R * 16] compact int8 descriptors
    std::vector<std::uint32_t> offsets;  // [D]
    std::vector<std::uint8_t> legal;  // [D]
    std::vector<std::uint8_t> chosen;  // [D]
    std::vector<std::uint8_t> seat;  // [D]
    std::vector<std::uint16_t> slot;  // [D]
    std::vector<float> target;  // [D]
    std::vector<std::uint8_t> forced_bits;  // [(D + 7) / 8] bitset (1 if legal == 1)
    std::vector<H3CorpGameRecord> games;  // [G]
};

// Host-only atomic writer & reader (used by selftests and tools without CUDA).
void write_h3corp_atomic(const std::filesystem::path& path, const H3CorpHostData& data);
[[nodiscard]] H3CorpHeader read_h3corp_header(const std::filesystem::path& path);
[[nodiscard]] H3CorpHostData read_h3corp_host(
    const std::filesystem::path& path,
    bool verify_crc = true
);

// GPU device pointers matching the compact rollout/BC archive layout.
struct H3CorpGpuViews {
    std::uint16_t* tokens = nullptr;
    std::int8_t* desc_i8 = nullptr;
    std::uint32_t* offsets = nullptr;
    std::uint8_t* legal_count = nullptr;
    std::uint8_t* chosen_idx = nullptr;
    std::uint8_t* seat = nullptr;
    std::uint16_t* slot = nullptr;
    float* target = nullptr;
};

// Copy from GPU to disk through a double-buffered ring of two 64 MiB pinned host
// buffers, with atomic rename, fsync, and CRC32C.
void write_h3corp_from_gpu(
    const std::filesystem::path& path,
    const H3CorpGpuViews& d_views,
    std::uint64_t num_decisions,
    std::uint64_t num_candidates,
    std::span<const H3CorpGameRecord> games,
    cudaStream_t stream = nullptr
);

// Copy from disk to GPU through the same double-buffered pinned ring, verifying
// CRC32C when requested. When `skip_aux_gpu` is true (behaviour cloning), seat,
// slot, and target sections are omitted from GPU allocation and H2D upload while
// still being hashed into the payload CRC when `verify_crc` is true.
void read_h3corp_to_gpu(
    const std::filesystem::path& path,
    GpuArena& dst_arena,
    H3CorpGpuViews& out_views,
    std::vector<std::uint8_t>* out_h_legal_count,
    std::vector<H3CorpGameRecord>* out_games,
    H3CorpHeader* out_header,
    cudaStream_t stream = nullptr,
    bool verify_crc = true,
    bool skip_aux_gpu = false
);

}  // namespace hydra3
