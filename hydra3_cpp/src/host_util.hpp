#pragma once

#include <unistd.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace hydra3::host_util {

// Append RFC 8259 JSON-escaped string content (without surrounding quotes).
inline void append_json_escaped_content(std::string& out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (const char raw_c : s) {
        const auto c = static_cast<unsigned char>(raw_c);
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
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4U) & 0xFU]);
                    out.push_back(kHex[c & 0xFU]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
}

// Append RFC 8259 JSON-quoted string literal ("...") to `out`.
inline void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    append_json_escaped_content(out, s);
    out.push_back('"');
}

// Return an RFC 8259 JSON-quoted string literal ("...").
[[nodiscard]] inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2U);
    append_json_escaped(out, s);
    return out;
}

// RAII owner for a POSIX file descriptor.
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

}  // namespace hydra3::host_util
