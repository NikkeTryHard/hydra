#pragma once

#include <unistd.h>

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
    // Isolate parallel ctest / compute-sanitizer processes so concurrent runs never race on disk.
    base /= "h3_test_p" + std::to_string(static_cast<unsigned long>(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    return (base / leaf).string();
}

}  // namespace hydra3::v72::test_util
