#include <cctype>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "params_internal.hpp"
#include "params_json.hpp"

namespace hydra3::v72 {

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8U);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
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
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string format_shape(const std::vector<Sz>& shape) {
    std::ostringstream os;
    os << "[";
    for (Sz i = 0U; i < shape.size(); ++i) {
        if (i > 0U) {
            os << ",";
        }
        os << shape[i];
    }
    os << "]";
    return os.str();
}

void skip_json_ws(const std::string& s, Sz& pos) noexcept {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])) != 0) {
        ++pos;
    }
}

std::string parse_json_str(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        throw std::runtime_error("v72 load_safetensors: expected JSON string");
    }
    ++pos;
    std::string out;
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') {
            return out;
        }
        if (ch == '\\') {
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON escape");
            }
            const char esc = s[pos++];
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
                    if (pos + 4U > s.size()) {
                        throw std::runtime_error("v72 load_safetensors: invalid \\u escape");
                    }
                    const unsigned long cp = std::stoul(s.substr(pos, 4U), nullptr, 16);
                    pos += 4U;
                    out.push_back(static_cast<char>(cp & 0x7FU));
                    break;
                }
                default:
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(ch);
        }
    }
    throw std::runtime_error("v72 load_safetensors: unterminated JSON string");
}

Sz parse_json_uint(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    const Sz start = pos;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])) != 0) {
        ++pos;
    }
    if (pos == start) {
        throw std::runtime_error("v72 load_safetensors: expected unsigned integer in header");
    }
    return static_cast<Sz>(std::stoull(s.substr(start, pos - start)));
}

std::vector<Sz> parse_json_uint_array(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        throw std::runtime_error("v72 load_safetensors: expected '[' in header");
    }
    ++pos;
    std::vector<Sz> vals;
    skip_json_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return vals;
    }
    while (true) {
        vals.push_back(parse_json_uint(s, pos));
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated array in header");
        }
        if (s[pos] == ']') {
            ++pos;
            return vals;
        }
        if (s[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or ']' in array");
        }
        ++pos;
    }
}

void skip_json_value(const std::string& s, Sz& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size()) {
        throw std::runtime_error("v72 load_safetensors: unexpected end of JSON header");
    }
    const char ch = s[pos];
    if (ch == '"') {
        (void)parse_json_str(s, pos);
        return;
    }
    if (ch == '{') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return;
        }
        while (true) {
            (void)parse_json_str(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') {
                throw std::runtime_error("v72 load_safetensors: expected ':' in JSON object");
            }
            ++pos;
            skip_json_value(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON object");
            }
            if (s[pos] == '}') {
                ++pos;
                return;
            }
            if (s[pos] != ',') {
                throw std::runtime_error("v72 load_safetensors: expected ',' or '}'");
            }
            ++pos;
        }
    }
    if (ch == '[') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return;
        }
        while (true) {
            skip_json_value(s, pos);
            skip_json_ws(s, pos);
            if (pos >= s.size()) {
                throw std::runtime_error("v72 load_safetensors: unterminated JSON array");
            }
            if (s[pos] == ']') {
                ++pos;
                return;
            }
            if (s[pos] != ',') {
                throw std::runtime_error("v72 load_safetensors: expected ',' or ']'");
            }
            ++pos;
        }
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           std::isspace(static_cast<unsigned char>(s[pos])) == 0) {
        ++pos;
    }
}

void parse_json_metadata_obj(
    const std::string& s,
    Sz& pos,
    std::unordered_map<std::string, std::string>* meta_out
) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') {
        skip_json_value(s, pos);
        return;
    }
    ++pos;
    skip_json_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') {
        ++pos;
        return;
    }
    while (true) {
        const std::string mk = parse_json_str(s, pos);
        skip_json_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') {
            throw std::runtime_error("v72 load_safetensors: expected ':' in __metadata__");
        }
        ++pos;
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unexpected end of __metadata__");
        }
        if (s[pos] == '"') {
            const std::string mv = parse_json_str(s, pos);
            if (meta_out != nullptr) {
                (*meta_out)[mk] = mv;
            }
        } else if (s[pos] != '{' && s[pos] != '[') {
            const Sz v0 = pos;
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' &&
                   std::isspace(static_cast<unsigned char>(s[pos])) == 0) {
                ++pos;
            }
            if (meta_out != nullptr && pos > v0) {
                (*meta_out)[mk] = s.substr(v0, pos - v0);
            }
        } else {
            skip_json_value(s, pos);
        }
        skip_json_ws(s, pos);
        if (pos >= s.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated __metadata__");
        }
        if (s[pos] == '}') {
            ++pos;
            return;
        }
        if (s[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or '}' in __metadata__");
        }
        ++pos;
    }
}

std::unordered_map<std::string, SafetensorsEntry> parse_safetensors_header(
    const std::string& hstr,
    std::unordered_map<std::string, std::string>* meta_out
) {
    std::unordered_map<std::string, SafetensorsEntry> entries;
    Sz pos = 0U;
    skip_json_ws(hstr, pos);
    if (pos >= hstr.size() || hstr[pos] != '{') {
        throw std::runtime_error("v72 load_safetensors: header must be a JSON object");
    }
    ++pos;
    skip_json_ws(hstr, pos);
    if (pos < hstr.size() && hstr[pos] == '}') {
        return entries;
    }
    while (true) {
        const std::string key = parse_json_str(hstr, pos);
        skip_json_ws(hstr, pos);
        if (pos >= hstr.size() || hstr[pos] != ':') {
            throw std::runtime_error("v72 load_safetensors: expected ':' after key " + key);
        }
        ++pos;
        if (key == "__metadata__") {
            parse_json_metadata_obj(hstr, pos, meta_out);
        } else {
            skip_json_ws(hstr, pos);
            if (pos >= hstr.size() || hstr[pos] != '{') {
                throw std::runtime_error("v72 load_safetensors: malformed entry " + key);
            }
            ++pos;
            SafetensorsEntry ent{};
            skip_json_ws(hstr, pos);
            if (pos < hstr.size() && hstr[pos] != '}') {
                while (true) {
                    const std::string field = parse_json_str(hstr, pos);
                    skip_json_ws(hstr, pos);
                    if (pos >= hstr.size() || hstr[pos] != ':') {
                        throw std::runtime_error("v72 load_safetensors: malformed field in " + key);
                    }
                    ++pos;
                    if (field == "dtype") {
                        ent.dtype = parse_json_str(hstr, pos);
                        ent.has_dtype = true;
                    } else if (field == "shape") {
                        ent.shape = parse_json_uint_array(hstr, pos);
                        ent.has_shape = true;
                    } else if (field == "data_offsets") {
                        const auto offs = parse_json_uint_array(hstr, pos);
                        if (offs.size() != 2U) {
                            throw std::runtime_error(
                                "v72 load_safetensors: invalid data_offsets on " + key
                            );
                        }
                        ent.b0 = offs[0];
                        ent.b1 = offs[1];
                        ent.has_offsets = true;
                    } else {
                        skip_json_value(hstr, pos);
                    }
                    skip_json_ws(hstr, pos);
                    if (pos >= hstr.size()) {
                        throw std::runtime_error("v72 load_safetensors: unterminated entry " + key);
                    }
                    if (hstr[pos] == '}') {
                        ++pos;
                        break;
                    }
                    if (hstr[pos] != ',') {
                        throw std::runtime_error("v72 load_safetensors: expected ',' in " + key);
                    }
                    ++pos;
                }
            } else if (pos < hstr.size()) {
                ++pos;
            }
            entries.emplace(key, std::move(ent));
        }
        skip_json_ws(hstr, pos);
        if (pos >= hstr.size()) {
            throw std::runtime_error("v72 load_safetensors: unterminated top-level header");
        }
        if (hstr[pos] == '}') {
            break;
        }
        if (hstr[pos] != ',') {
            throw std::runtime_error("v72 load_safetensors: expected ',' or '}' in header");
        }
        ++pos;
    }
    return entries;
}

}  // namespace hydra3::v72
