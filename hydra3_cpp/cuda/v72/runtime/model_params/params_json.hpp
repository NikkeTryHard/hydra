#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "params_internal.hpp"

namespace hydra3::v72 {

struct SafetensorsEntry {
    std::string dtype;
    std::vector<Sz> shape;
    Sz b0 = 0U;
    Sz b1 = 0U;
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
};

std::string json_escape_str(const std::string& s);
std::string format_shape(const std::vector<Sz>& shape);
std::unordered_map<std::string, SafetensorsEntry> parse_safetensors_header(
    const std::string& hstr,
    std::unordered_map<std::string, std::string>* meta_out = nullptr
);

}  // namespace hydra3::v72
