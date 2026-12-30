#include "tests/v8_search_select_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_search_select_host {

void req(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

double u01_test(std::uint64_t& st) noexcept {
    st = splitmix64_select(st);
    return static_cast<double>(st >> 11U) * (1.0 / 9007199254740992.0);
}

}  // namespace hydra3_tpu_tests::v8_search_select_host
