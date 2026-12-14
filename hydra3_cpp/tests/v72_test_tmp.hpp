#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

namespace hydra3::v72::test_util {

inline std::string tmp_path(const std::string& leaf) {
    std::filesystem::path base;
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        base = std::filesystem::path(home) / "tmp";
    } else {
        base = std::filesystem::temp_directory_path();
    }
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    return (base / leaf).string();
}

}  // namespace hydra3::v72::test_util
