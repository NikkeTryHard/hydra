#include "hydra3/io_safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "host_util.hpp"
#include "io_safetensors_internal.hpp"

namespace hydra3 {

struct SafeTensorsFile::AlignedCache {
    std::mutex mu;
    std::map<std::string, std::vector<std::uint64_t>> buffers;
};

SafeTensorsFile::SafeTensorsFile(const std::filesystem::path& path)
    : aligned_cache_(std::make_unique<AlignedCache>()) {
    host_util::FdGuard fd(::open(path.c_str(), O_RDONLY));
    if (fd.get() < 0) {
        throw std::runtime_error("open failed for " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed for " + path.string() + ": " + std::strerror(errno));
    }
    if (st.st_size < 8) {
        throw std::runtime_error("safetensors file too small: " + path.string());
    }
    mapped_size_ = static_cast<std::size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd.get(), 0);
    const int map_err = errno;
    fd.reset();
    if (ptr == MAP_FAILED) {
        throw std::runtime_error(
            "mmap failed for " + path.string() + ": " + std::strerror(map_err)
        );
    }
    mapped_ = static_cast<std::byte*>(ptr);

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, sizeof(header_len));
    if (header_len == 0 || header_len > safetensors_detail::kMaxHeaderBytes ||
        8U + header_len > mapped_size_) {
        unmap();
        throw std::runtime_error("invalid safetensors header length in " + path.string());
    }
    data_base_ = 8U + static_cast<std::size_t>(header_len);
    const std::size_t payload_len = mapped_size_ - data_base_;

    const std::string_view header_sv(
        reinterpret_cast<const char*>(mapped_ + 8U),
        static_cast<std::size_t>(header_len)
    );
    try {
        safetensors_detail::parse_header(header_sv, payload_len, metadata_, tensors_);
    } catch (...) {
        unmap();
        throw;
    }
}

SafeTensorsFile::~SafeTensorsFile() {
    unmap();
}

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& other) noexcept
    : mapped_(other.mapped_),
      mapped_size_(other.mapped_size_),
      data_base_(other.data_base_),
      metadata_(std::move(other.metadata_)),
      tensors_(std::move(other.tensors_)),
      aligned_cache_(std::move(other.aligned_cache_)) {
    other.mapped_ = nullptr;
    other.mapped_size_ = 0;
    other.data_base_ = 0;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& other) noexcept {
    if (this != &other) {
        unmap();
        mapped_ = other.mapped_;
        mapped_size_ = other.mapped_size_;
        data_base_ = other.data_base_;
        metadata_ = std::move(other.metadata_);
        tensors_ = std::move(other.tensors_);
        aligned_cache_ = std::move(other.aligned_cache_);
        other.mapped_ = nullptr;
        other.mapped_size_ = 0;
        other.data_base_ = 0;
    }
    return *this;
}

void SafeTensorsFile::unmap() noexcept {
    if (mapped_ != nullptr && mapped_size_ > 0) {
        ::munmap(mapped_, mapped_size_);
    }
    mapped_ = nullptr;
    mapped_size_ = 0;
    data_base_ = 0;
}

bool SafeTensorsFile::has_tensor(std::string_view name) const noexcept {
    return tensors_.contains(std::string(name));
}

const StTensorInfo& SafeTensorsFile::info(std::string_view name) const {
    const auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        throw std::runtime_error("missing safetensors entry: " + std::string(name));
    }
    return it->second;
}

std::span<const std::byte> SafeTensorsFile::bytes(std::string_view name) const {
    const StTensorInfo& ti = info(name);
    return {mapped_ + data_base_ + ti.data_begin, ti.nbytes()};
}

std::span<const std::byte> SafeTensorsFile::aligned_bytes(
    std::string_view name,
    std::size_t align
) const {
    const std::span<const std::byte> raw = bytes(name);
    if (raw.empty() || align <= 1U ||
        (reinterpret_cast<std::uintptr_t>(raw.data()) % align) == 0U) {
        return raw;
    }
    if (align > alignof(std::uint64_t) || aligned_cache_ == nullptr) {
        throw std::runtime_error("safetensors unaligned tensor view for " + std::string(name));
    }
    const std::scoped_lock lk(aligned_cache_->mu);
    const std::string key(name);
    auto it = aligned_cache_->buffers.find(key);
    if (it == aligned_cache_->buffers.end()) {
        const std::size_t words = (raw.size() + sizeof(std::uint64_t) - 1U) / sizeof(std::uint64_t);
        std::vector<std::uint64_t> buf(words, 0ULL);
        std::memcpy(buf.data(), raw.data(), raw.size());
        it = aligned_cache_->buffers.emplace(key, std::move(buf)).first;
    }
    return {reinterpret_cast<const std::byte*>(it->second.data()), raw.size()};
}

}  // namespace hydra3
