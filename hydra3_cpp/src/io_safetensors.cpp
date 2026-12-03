#include "hydra3/io_safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace hydra3 {

std::size_t st_dtype_bytes(StDtype dtype) noexcept {
    switch (dtype) {
        case StDtype::F32:
        case StDtype::I32:
            return 4U;
        case StDtype::BF16:
        case StDtype::F16:
        case StDtype::I16:
            return 2U;
        case StDtype::F64:
        case StDtype::I64:
            return 8U;
        case StDtype::I8:
        case StDtype::U8:
            return 1U;
    }
    return 0U;
}

std::string_view st_dtype_name(StDtype dtype) noexcept {
    switch (dtype) {
        case StDtype::F32:
            return "F32";
        case StDtype::BF16:
            return "BF16";
        case StDtype::F16:
            return "F16";
        case StDtype::F64:
            return "F64";
        case StDtype::I32:
            return "I32";
        case StDtype::I64:
            return "I64";
        case StDtype::I16:
            return "I16";
        case StDtype::I8:
            return "I8";
        case StDtype::U8:
            return "U8";
    }
    return "F32";
}

StDtype parse_st_dtype(std::string_view name) {
    if (name == "F32") {
        return StDtype::F32;
    }
    if (name == "BF16") {
        return StDtype::BF16;
    }
    if (name == "F16") {
        return StDtype::F16;
    }
    if (name == "F64") {
        return StDtype::F64;
    }
    if (name == "I32") {
        return StDtype::I32;
    }
    if (name == "I64") {
        return StDtype::I64;
    }
    if (name == "I16") {
        return StDtype::I16;
    }
    if (name == "I8") {
        return StDtype::I8;
    }
    if (name == "U8") {
        return StDtype::U8;
    }
    throw std::runtime_error("unsupported safetensors dtype: " + std::string(name));
}

namespace {

constexpr std::size_t kMaxHeaderBytes = 100U * 1024U * 1024U;  // 100 MiB spec cap

class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : src_(src) {}

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] char peek() {
        skip_ws();
        if (pos_ >= src_.size()) {
            throw std::runtime_error("unexpected end of safetensors JSON header");
        }
        return src_[pos_];
    }

    void expect(char expected) {
        if (peek() != expected) {
            throw std::runtime_error(std::string("safetensors JSON: expected '") + expected + "'");
        }
        ++pos_;
    }

    [[nodiscard]] std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    throw std::runtime_error("truncated escape in safetensors JSON");
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':
                    case '\\':
                    case '/':
                        out.push_back(esc);
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u': {
                        if (pos_ + 4U > src_.size()) {
                            throw std::runtime_error("truncated \\u escape in safetensors JSON");
                        }
                        std::uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = src_[pos_++];
                            cp <<= 4U;
                            if (h >= '0' && h <= '9') {
                                cp |= static_cast<std::uint32_t>(h - '0');
                            } else if (h >= 'a' && h <= 'f') {
                                cp |= static_cast<std::uint32_t>(h - 'a' + 10);
                            } else if (h >= 'A' && h <= 'F') {
                                cp |= static_cast<std::uint32_t>(h - 'A' + 10);
                            } else {
                                throw std::runtime_error("invalid hex in \\u escape");
                            }
                        }
                        if (cp < 0x80U) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800U) {
                            out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        } else {
                            out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
                            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
                            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("invalid escape sequence in safetensors JSON");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string in safetensors JSON");
    }

    [[nodiscard]] std::size_t parse_uint() {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            throw std::runtime_error("expected unsigned integer in safetensors JSON");
        }
        std::size_t val = 0;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const auto d = static_cast<std::size_t>(src_[pos_++] - '0');
            if (val > (static_cast<std::size_t>(-1) - d) / 10U) {
                throw std::runtime_error("integer overflow in safetensors JSON");
            }
            val = val * 10U + d;
        }
        return val;
    }

    [[nodiscard]] std::vector<std::size_t> parse_uint_array() {
        expect('[');
        std::vector<std::size_t> arr;
        if (peek() == ']') {
            ++pos_;
            return arr;
        }
        for (;;) {
            arr.push_back(parse_uint());
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return arr;
            }
            expect(',');
        }
    }

    [[nodiscard]] bool at_end() noexcept {
        skip_ws();
        return pos_ == src_.size();
    }

private:
    std::string_view src_;
    std::size_t pos_ = 0;
};

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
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
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4U) & 0xFU]);
                    out.push_back(kHex[c & 0xFU]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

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

SafeTensorsFile::SafeTensorsFile(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("open failed for " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("fstat failed for " + path.string() + ": " + std::strerror(err));
    }
    if (st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("safetensors file too small: " + path.string());
    }
    mapped_size_ = static_cast<std::size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_err = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error(
            "mmap failed for " + path.string() + ": " + std::strerror(map_err)
        );
    }
    mapped_ = static_cast<const std::byte*>(ptr);

    std::uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, sizeof(header_len));
    if (header_len == 0 || header_len > kMaxHeaderBytes || 8U + header_len > mapped_size_) {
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
        JsonCursor cur(header_sv);
        cur.expect('{');
        if (cur.peek() != '}') {
            for (;;) {
                const std::string key = cur.parse_string();
                cur.expect(':');
                if (key == "__metadata__") {
                    cur.expect('{');
                    if (cur.peek() != '}') {
                        for (;;) {
                            const std::string mk = cur.parse_string();
                            cur.expect(':');
                            const std::string mv = cur.parse_string();
                            metadata_.emplace(mk, mv);
                            if (cur.peek() == '}') {
                                cur.expect('}');
                                break;
                            }
                            cur.expect(',');
                        }
                    } else {
                        cur.expect('}');
                    }
                } else {
                    StTensorInfo ti{};
                    bool has_dtype = false;
                    bool has_shape = false;
                    bool has_offsets = false;
                    cur.expect('{');
                    if (cur.peek() != '}') {
                        for (;;) {
                            const std::string fk = cur.parse_string();
                            cur.expect(':');
                            if (fk == "dtype") {
                                ti.dtype = parse_st_dtype(cur.parse_string());
                                has_dtype = true;
                            } else if (fk == "shape") {
                                ti.shape = cur.parse_uint_array();
                                has_shape = true;
                            } else if (fk == "data_offsets") {
                                const auto offs = cur.parse_uint_array();
                                if (offs.size() != 2U) {
                                    throw std::runtime_error("data_offsets must have 2 elements");
                                }
                                ti.data_begin = offs[0];
                                ti.data_end = offs[1];
                                has_offsets = true;
                            } else {
                                throw std::runtime_error("unknown tensor header field: " + fk);
                            }
                            if (cur.peek() == '}') {
                                cur.expect('}');
                                break;
                            }
                            cur.expect(',');
                        }
                    } else {
                        cur.expect('}');
                    }
                    if (!has_dtype || !has_shape || !has_offsets) {
                        throw std::runtime_error("incomplete tensor entry: " + key);
                    }
                    if (ti.data_begin > ti.data_end || ti.data_end > payload_len) {
                        throw std::runtime_error("out-of-bounds data_offsets for: " + key);
                    }
                    const std::size_t expected_bytes = ti.numel() * st_dtype_bytes(ti.dtype);
                    if (ti.nbytes() != expected_bytes) {
                        throw std::runtime_error("byte size mismatch for tensor: " + key);
                    }
                    tensors_.emplace(key, std::move(ti));
                }
                if (cur.peek() == '}') {
                    cur.expect('}');
                    break;
                }
                cur.expect(',');
            }
        } else {
            cur.expect('}');
        }
        if (!cur.at_end()) {
            throw std::runtime_error("trailing garbage in safetensors JSON header");
        }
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
      tensors_(std::move(other.tensors_)) {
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
        other.mapped_ = nullptr;
        other.mapped_size_ = 0;
        other.data_base_ = 0;
    }
    return *this;
}

void SafeTensorsFile::unmap() noexcept {
    if (mapped_ != nullptr && mapped_size_ > 0) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        ::munmap(const_cast<std::byte*>(mapped_), mapped_size_);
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
    std::ranges::sort(ordered, [](const StWriteTensor* a, const StWriteTensor* b) {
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
            append_json_escaped(header, k);
            header.push_back(':');
            append_json_escaped(header, v);
        }
        header.push_back('}');
        first = false;
    }

    std::size_t offset = 0;
    for (const StWriteTensor* t : ordered) {
        std::size_t numel = 1;
        for (const std::size_t d : t->shape) {
            numel *= d;
        }
        const std::size_t expected = numel * st_dtype_bytes(t->dtype);
        if (t->data.size() != expected) {
            throw std::invalid_argument("write_safetensors_atomic byte mismatch for " + t->name);
        }
        if (!first) {
            header.push_back(',');
        }
        first = false;
        append_json_escaped(header, t->name);
        header += ":{\"dtype\":";
        append_json_escaped(header, st_dtype_name(t->dtype));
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
    const int fd = ::mkstemp(tmpl_buf.data());
    if (fd < 0) {
        throw std::runtime_error("mkstemp failed: " + std::string(std::strerror(errno)));
    }
    const std::filesystem::path tmp_path(tmpl_buf.data());

    try {
        const auto header_len = static_cast<std::uint64_t>(header.size());
        write_all(fd, reinterpret_cast<const std::byte*>(&header_len), sizeof(header_len));
        write_all(fd, reinterpret_cast<const std::byte*>(header.data()), header.size());
        for (const StWriteTensor* t : ordered) {
            if (!t->data.empty()) {
                write_all(fd, t->data.data(), t->data.size());
            }
        }
        if (::fsync(fd) != 0) {
            throw std::runtime_error(std::string("fsync failed: ") + std::strerror(errno));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error(std::string("close failed: ") + std::strerror(errno));
        }
        if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(std::string("rename failed: ") + std::strerror(errno));
        }
        const int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        if (dir_fd >= 0) {
            const int drc = ::fsync(dir_fd);
            ::close(dir_fd);
            if (drc != 0) {
                throw std::runtime_error(std::string("dir fsync failed: ") + std::strerror(errno));
            }
        }
    } catch (...) {
        ::unlink(tmp_path.c_str());
        throw;
    }
}

}  // namespace hydra3
