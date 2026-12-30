#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "host_util.hpp"
#include "hydra3/io_safetensors.hpp"
#include "io_safetensors_internal.hpp"

namespace hydra3 {
namespace {

void write_all(int fd, const std::byte* buf, std::size_t len) {
    std::size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(fd, buf + written, len - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("write failed: ") + std::strerror(errno));
        }
        written += static_cast<std::size_t>(n);
    }
}

}  // namespace

void write_safetensors_atomic(
    const std::filesystem::path& path,
    std::span<const StWriteTensor> tensors,
    const std::map<std::string, std::string>& metadata
) {
    std::vector<const StWriteTensor*> ordered;
    ordered.reserve(tensors.size());
    for (const auto& t : tensors) {
        ordered.push_back(&t);
    }
    // Order wider dtypes first (matching HuggingFace safetensors), so every tensor written by
    // Hydra3 lands at its natural dtype alignment for zero-copy mmap views without padding bytes.
    std::ranges::sort(ordered, [](const StWriteTensor* a, const StWriteTensor* b) {
        const std::size_t ab = st_dtype_bytes(a->dtype);
        const std::size_t bb = st_dtype_bytes(b->dtype);
        if (ab != bb) {
            return ab > bb;
        }
        return a->name < b->name;
    });

    std::string header = "{";
    bool first = true;
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto& [k, v] : metadata) {
            if (!mfirst) {
                header.push_back(',');
            }
            mfirst = false;
            host_util::append_json_escaped(header, k);
            header.push_back(':');
            host_util::append_json_escaped(header, v);
        }
        header.push_back('}');
        first = false;
    }

    std::size_t offset = 0;
    for (const StWriteTensor* t : ordered) {
        std::size_t numel = 1U;
        for (const std::size_t d : t->shape) {
            numel = safetensors_detail::checked_mul_size(
                numel,
                d,
                "write_safetensors_atomic shape overflow"
            );
        }
        const std::size_t expected = safetensors_detail::checked_mul_size(
            numel,
            st_dtype_bytes(t->dtype),
            "write_safetensors_atomic byte size overflow"
        );
        if (t->data.size() != expected) {
            throw std::invalid_argument("write_safetensors_atomic byte mismatch for " + t->name);
        }
        if (t->data.size() > (std::numeric_limits<std::size_t>::max() - offset)) {
            throw std::overflow_error("write_safetensors_atomic offset overflow");
        }
        if (!first) {
            header.push_back(',');
        }
        first = false;
        host_util::append_json_escaped(header, t->name);
        header += ":{\"dtype\":";
        host_util::append_json_escaped(header, st_dtype_name(t->dtype));
        header += ",\"shape\":[";
        for (std::size_t i = 0; i < t->shape.size(); ++i) {
            if (i > 0) {
                header.push_back(',');
            }
            header += std::to_string(t->shape[i]);
        }
        header += "],\"data_offsets\":[";
        header += std::to_string(offset);
        header.push_back(',');
        offset += t->data.size();
        header += std::to_string(offset);
        header += "]}";
    }
    header.push_back('}');

    while ((header.size() % 8U) != 0U) {
        header.push_back(' ');
    }

    const std::filesystem::path parent =
        path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    std::filesystem::create_directories(parent);

    std::string tmp_tmpl = (parent / ("." + path.filename().string() + ".XXXXXX")).string();
    std::vector<char> tmpl_buf(tmp_tmpl.begin(), tmp_tmpl.end());
    tmpl_buf.push_back('\0');
    host_util::FdGuard fd(::mkstemp(tmpl_buf.data()));
    if (fd.get() < 0) {
        throw std::runtime_error("mkstemp failed: " + std::string(std::strerror(errno)));
    }
    const std::filesystem::path tmp_path(tmpl_buf.data());

    try {
        const auto header_len = static_cast<std::uint64_t>(header.size());
        write_all(fd.get(), reinterpret_cast<const std::byte*>(&header_len), sizeof(header_len));
        write_all(fd.get(), reinterpret_cast<const std::byte*>(header.data()), header.size());
        for (const StWriteTensor* t : ordered) {
            if (!t->data.empty()) {
                write_all(fd.get(), t->data.data(), t->data.size());
            }
        }
        if (::fsync(fd.get()) != 0) {
            throw std::runtime_error(std::string("fsync failed: ") + std::strerror(errno));
        }
        if (fd.close_checked() != 0) {
            throw std::runtime_error(std::string("close failed: ") + std::strerror(errno));
        }
        if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(std::string("rename failed: ") + std::strerror(errno));
        }
        host_util::FdGuard dir_fd(::open(parent.c_str(), O_RDONLY | O_DIRECTORY));
        if (dir_fd.get() >= 0) {
            const int drc = ::fsync(dir_fd.get());
            const int err = errno;
            dir_fd.reset();
            if (drc != 0) {
                throw std::runtime_error(std::string("dir fsync failed: ") + std::strerror(err));
            }
        }
    } catch (...) {
        fd.reset();
        ::unlink(tmp_path.c_str());
        throw;
    }
}

}  // namespace hydra3
