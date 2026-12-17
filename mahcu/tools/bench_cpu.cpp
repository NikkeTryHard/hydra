// CPU reference throughput: the same rule core and self-play policy as the
// CUDA benchmark, for an apples-to-apples comparison of the two builds.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace {

bool parse_int(const char* text, int& value) {
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int games = 1024;
    int decisions = 256;
    int warmup = 32;
    std::string tables_dir = "mahcu/assets";
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--games") == 0 && index + 1 < argc) {
            parse_int(argv[++index], games);
        } else if (std::strcmp(argv[index], "--decisions") == 0 && index + 1 < argc) {
            parse_int(argv[++index], decisions);
        } else if (std::strcmp(argv[index], "--warmup") == 0 && index + 1 < argc) {
            parse_int(argv[++index], warmup);
        } else if (std::strcmp(argv[index], "--tables") == 0 && index + 1 < argc) {
            tables_dir = argv[++index];
        }
    }

    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::fprintf(stderr, "tables: %s\n", error.c_str());
        return 1;
    }
    mahcu::EngineConfig config;
    std::vector<mahcu::State> states(static_cast<std::size_t>(games));
    std::vector<mahcu::u32> deals(static_cast<std::size_t>(games), 0);
    std::vector<mahcu::WallRng> policies(static_cast<std::size_t>(games));
    const auto reset = [&] {
        for (int game = 0; game < games; ++game) {
            const auto index = static_cast<std::size_t>(game);
            deals[index] = 0;
            policies[index] = mahcu::WallRng{
                static_cast<mahcu::u64>(0x1234567890ABCDEFULL) + static_cast<mahcu::u64>(game)
            };
            mahcu::reset_with_seed(
                tables.view,
                states[index],
                static_cast<mahcu::u64>(0xABCDEF0123456789ULL) + static_cast<mahcu::u64>(game),
                deals[index],
                config
            );
        }
    };
    const auto run = [&](int count) {
        for (int decision = 0; decision < count; ++decision) {
            for (int game = 0; game < games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                if (states[index].terminated || states[index].truncated) {
                    mahcu::reset_with_seed(
                        tables.view,
                        states[index],
                        static_cast<mahcu::u64>(0xABCDEF0123456789ULL) +
                            static_cast<mahcu::u64>(game),
                        deals[index],
                        config
                    );
                }
                const int action = mahcu::choose_self_play_action(states[index], policies[index]);
                mahcu::step_with_seed(
                    tables.view,
                    states[index],
                    action,
                    static_cast<mahcu::u64>(0xABCDEF0123456789ULL) + static_cast<mahcu::u64>(game),
                    deals[index],
                    config
                );
            }
        }
    };

    reset();
    run(warmup);
    const auto start = std::chrono::steady_clock::now();
    run(decisions);
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    const double decisions_count = static_cast<double>(games) * static_cast<double>(decisions);
    std::printf(
        "cpu games=%d decisions=%d elapsed=%.3fs decisions_per_s=%.0f\n",
        games,
        decisions,
        seconds,
        decisions_count / seconds
    );
    return 0;
}
