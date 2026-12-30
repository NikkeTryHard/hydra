#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

volatile std::sig_atomic_t g_v72_ddp_preempt_requested = 0;

extern "C" void handle_v72_ddp_sigusr1(int) noexcept {
    g_v72_ddp_preempt_requested = 1;
}

std::string resolve_ddp_critic_arch_name(const V72RlConfig& cfg) {
    if (cfg.critic_arch.empty() || cfg.critic_arch == "auto") {
        if (cfg.arch == "54m" || cfg.arch == "fast12m" || cfg.arch == "5m" ||
            cfg.arch == "5m_clean" || cfg.arch == "4m" || cfg.arch == "6m") {
            return cfg.arch;
        }
        return "14m";
    }
    return cfg.critic_arch;
}

void ddp_posix_write_all(int fd, const void* buf, Sz nbytes, const std::string& path) {
    const auto* ptr = static_cast<const std::uint8_t*>(buf);
    Sz rem = nbytes;
    while (rem > 0U) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "v72 ddp opt_state: write error on " + path + ": " + std::strerror(errno)
            );
        }
        if (w == 0) {
            throw std::runtime_error("v72 ddp opt_state: short write on " + path);
        }
        ptr += static_cast<Sz>(w);
        rem -= static_cast<Sz>(w);
    }
}

}  // namespace hydra3::v72::ddp
