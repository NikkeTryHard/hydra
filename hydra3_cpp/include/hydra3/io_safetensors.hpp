#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hydra3 {

enum class StDtype : std::uint8_t {
    F32,
    BF16,
    F16,
    F64,
    I32,
    I64,
    I16,
    I8,
    U8,
};

[[nodiscard]] std::size_t st_dtype_bytes(StDtype dtype) noexcept;
[[nodiscard]] std::string_view st_dtype_name(StDtype dtype) noexcept;
[[nodiscard]] StDtype parse_st_dtype(std::string_view name);

struct StTensorInfo {
    StDtype dtype = StDtype::F32;
    std::vector<std::size_t> shape;
    std::size_t data_begin = 0;
    std::size_t data_end = 0;

    [[nodiscard]] std::size_t numel() const noexcept {
        std::size_t n = 1;
        for (const std::size_t d : shape) {
            n *= d;
        }
        return n;
    }

    [[nodiscard]] std::size_t nbytes() const noexcept {
        return data_end - data_begin;
    }
};

struct StWriteTensor {
    std::string name;
    StDtype dtype = StDtype::F32;
    std::vector<std::size_t> shape;
    std::span<const std::byte> data;
};

// Zero-copy mmap reader for HuggingFace safetensors files.
class SafeTensorsFile {
public:
    explicit SafeTensorsFile(const std::filesystem::path& path);
    ~SafeTensorsFile();

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&& other) noexcept;
    SafeTensorsFile& operator=(SafeTensorsFile&& other) noexcept;

    [[nodiscard]] const std::map<std::string, std::string>& metadata() const noexcept {
        return metadata_;
    }

    [[nodiscard]] const std::map<std::string, StTensorInfo>& tensors() const noexcept {
        return tensors_;
    }

    [[nodiscard]] bool has_tensor(std::string_view name) const noexcept;
    [[nodiscard]] const StTensorInfo& info(std::string_view name) const;
    [[nodiscard]] std::span<const std::byte> bytes(std::string_view name) const;

    template <typename T>
    [[nodiscard]] std::span<const T> view(std::string_view name, StDtype expected) const {
        const StTensorInfo& ti = info(name);
        if (ti.dtype != expected) {
            throw std::runtime_error("safetensors dtype mismatch for " + std::string(name));
        }
        const std::span<const std::byte> raw = bytes(name);
        return {reinterpret_cast<const T*>(raw.data()), raw.size() / sizeof(T)};
    }

private:
    void unmap() noexcept;

    const std::byte* mapped_ = nullptr;
    std::size_t mapped_size_ = 0;
    std::size_t data_base_ = 0;
    std::map<std::string, std::string> metadata_;
    std::map<std::string, StTensorInfo> tensors_;
};

// Crash-safe safetensors writer: create a temporary file exclusively, write it,
// fsync the file, rename it into place, then fsync the directory.
void write_safetensors_atomic(
    const std::filesystem::path& path,
    std::span<const StWriteTensor> tensors,
    const std::map<std::string, std::string>& metadata
);

}  // namespace hydra3
