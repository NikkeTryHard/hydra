#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>

namespace hydra3 {

// Compile-time Git and CMake build provenance. All string storage lives in a
// tiny generated TU (`build_info_gen.cpp`) so changing Git HEAD never touches
// this header and never invalidates ccache for `.cpp` or `.cu` objects.
struct BuildInfo {
    const char* git_sha = "unknown";
    const char* git_branch = "unknown";
    bool git_dirty = false;
    const char* git_diff_sha256 = "";
    const char* build_type = "";
    const char* cuda_archs = "";
};

// Return the process-lifetime build provenance record populated at link time.
[[nodiscard]] const BuildInfo& get_build_info() noexcept;

// Compute lowercase 64-hex RFC-6234 SHA-256 digest of a contiguous byte span.
[[nodiscard]] std::string compute_sha256_bytes(std::span<const std::byte> data);

// Stream-hash a file in 64 KiB chunks. Returns an empty string when `path` is
// empty, missing, a directory, or cannot be opened; throws std::runtime_error
// only on a mid-stream I/O error.
[[nodiscard]] std::string compute_file_sha256(const std::filesystem::path& path);

// Compute and cache once per process the SHA-256 digest of `/proc/self/exe`.
[[nodiscard]] const std::string& compute_self_binary_sha256();

// Format `get_build_info()` and `compute_self_binary_sha256()` as a single-line
// JSON object suitable for `hydra3 version` and telemetry headers.
[[nodiscard]] std::string format_build_info_json();

}  // namespace hydra3
