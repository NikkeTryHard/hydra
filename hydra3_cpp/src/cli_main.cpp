#include <cstddef>
#include <cstdio>
#include <exception>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "v72_bc_state_bridge.hpp"

int main(int argc, char** argv) {
    try {
        const std::size_t n_args = (argc > 0) ? static_cast<std::size_t>(argc) : 0U;
        const auto args = hydra3::cli::expand_args(std::span<char*>(argv, n_args));
        if (args.empty() || args[0] == "-h" || args[0] == "--help") {
            hydra3::cli::print_usage();
            return args.empty() ? 2 : 0;
        }
        const std::string_view cmd = args[0];
        if (cmd == "init") {
            return hydra3::cli::cmd_init(args);
        }
        if (cmd == "eval") {
            if (hydra3::v71::should_dispatch_v71_eval(args)) {
                return hydra3::v71::cmd_eval_v71(args);
            }
            return hydra3::cli::cmd_eval(args);
        }
        if (cmd == "ppo") {
            if (hydra3::v71::should_dispatch_v71_ppo(args)) {
                return hydra3::v71::cmd_ppo_v71(args);
            }
            return hydra3::cli::cmd_ppo(args);
        }
        if (cmd == "bc") {
            return hydra3::cli::cmd_bc(args);
        }
        if (cmd == "bench") {
            return hydra3::cli::cmd_bench(args);
        }
        if (cmd == "mjai-serve") {
            return hydra3::cli::cmd_mjai_serve(args);
        }
        if (cmd == "distill-v72") {
            return hydra3::v72::cmd_distill_v72(args);
        }
        if (cmd == "ppo-v72") {
            return hydra3::v72::cmd_ppo_v72(args);
        }
        if (cmd == "bc-v72") {
            auto bc_args = args;
            std::vector<char*> bc_argv;
            bc_argv.reserve(bc_args.size());
            for (std::string& s : bc_args) {
                bc_argv.push_back(s.data());
            }
            return hydra3::v72::run_bc_v72_cli(static_cast<int>(bc_argv.size()), bc_argv.data());
        }
        if (cmd == "eval-v72") {
            return hydra3::v72::cmd_eval_v72(args);
        }
        if (cmd == "bnet-v72") {
            return hydra3::v72::cmd_bnet_v72(args);
        }
        if (cmd == "mjai-serve-v72") {
            return hydra3::v72::cmd_mjai_serve_v72(args);
        }
        if (cmd == "version" || cmd == "--version") {
            std::println("{}", hydra3::format_build_info_json());
            return 0;
        }
        std::println(stderr, "Unknown command: {}", args[0]);
        hydra3::cli::print_usage();
        return 2;
    } catch (const std::exception& ex) {
        (void)std::fputs("error: ", stderr);
        (void)std::fputs(ex.what(), stderr);
        (void)std::fputc('\n', stderr);
        return 1;
    } catch (...) {
        (void)std::fputs("error: unknown exception\n", stderr);
        return 1;
    }
}
