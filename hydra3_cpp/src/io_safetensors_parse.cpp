#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "io_safetensors_internal.hpp"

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

}  // namespace hydra3

namespace hydra3::safetensors_detail {
namespace {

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

    void append_unicode_escape(std::string& out) {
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
    }

    [[nodiscard]] std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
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
                case 'u':
                    append_unicode_escape(out);
                    break;
                default:
                    throw std::runtime_error("invalid escape sequence in safetensors JSON");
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

void parse_metadata_object(JsonCursor& cur, std::map<std::string, std::string>& metadata) {
    cur.expect('{');
    if (cur.peek() == '}') {
        cur.expect('}');
        return;
    }
    for (;;) {
        const std::string mk = cur.parse_string();
        cur.expect(':');
        const std::string mv = cur.parse_string();
        metadata.emplace(mk, mv);
        if (cur.peek() == '}') {
            cur.expect('}');
            return;
        }
        cur.expect(',');
    }
}

StTensorInfo parse_tensor_entry(JsonCursor& cur, const std::string& key, std::size_t payload_len) {
    StTensorInfo ti{};
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
    cur.expect('{');
    if (cur.peek() == '}') {
        cur.expect('}');
    } else {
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
    }
    if (!has_dtype || !has_shape || !has_offsets) {
        throw std::runtime_error("incomplete tensor entry: " + key);
    }
    if (ti.data_begin > ti.data_end || ti.data_end > payload_len) {
        throw std::runtime_error("out-of-bounds data_offsets for: " + key);
    }
    const std::size_t expected_bytes =
        checked_mul_size(ti.numel(), st_dtype_bytes(ti.dtype), "safetensors byte size overflow");
    if (ti.nbytes() != expected_bytes) {
        throw std::runtime_error("byte size mismatch for tensor: " + key);
    }
    return ti;
}

}  // namespace

void parse_header(
    std::string_view header_sv,
    std::size_t payload_len,
    std::map<std::string, std::string>& metadata,
    std::map<std::string, StTensorInfo>& tensors
) {
    JsonCursor cur(header_sv);
    cur.expect('{');
    if (cur.peek() != '}') {
        for (;;) {
            const std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "__metadata__") {
                parse_metadata_object(cur, metadata);
            } else {
                tensors.emplace(key, parse_tensor_entry(cur, key, payload_len));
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
}

}  // namespace hydra3::safetensors_detail
