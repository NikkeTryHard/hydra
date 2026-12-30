#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_ponder.hpp"

namespace hydra3::v72 {

int cmd_mjai_serve_v72(const std::vector<std::string>& args) {
    return run_mjai_serve_v72_io(args, std::cin, std::cout);
}

int run_mjai_serve_v72_io(
    const std::vector<std::string>& args,
    std::istream& in,
    std::ostream& out
) {
    const auto opt = mjai_v72_detail::parse_serve_v72_options(args);
    if (opt.cand_ckpt == "__help__") {
        return 0;
    }
    v72_select_gpu_target_by_name(opt.gpu_target);
#ifndef HYDRA3_HAS_BC_RUST
    (void)in;
    (void)out;
    throw std::runtime_error("hydra3 mjai-serve-v72 requires HYDRA3_HAS_BC_RUST");
#else
    mjai_v72_detail::MjaiV72Server srv(opt, out);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            if (!srv.handle_line(line)) {
                return 0;
            }
        } catch (const std::exception& ex) {
            mjai_v72_detail::write_line(
                out,
                "{\"error\":" + mjai_v72_detail::json_escape(ex.what()) + "}"
            );
            return 1;
        }
    }
    return 0;
#endif
}

}  // namespace hydra3::v72
