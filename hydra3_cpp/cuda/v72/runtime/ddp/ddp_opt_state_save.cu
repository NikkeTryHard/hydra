#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

void save_v72_ddp_opt_state(
    const std::string& path,
    bool use_muon,
    int cur_gen,
    U64 total_decisions,
    int actor_opt_step,
    int privq_opt_step,
    const V72ModelParams& actor,
    const V72ModelParams& privq,
    const DdpOptPtrs& opt
) {
    const bool has_gpa_z = (opt.actor_gpa_z != nullptr && actor.total_numel > 0U);
    DdpOptStateHeader hdr{};
    hdr.version = kDdpOptStateVersion;
    hdr.use_muon = (use_muon ? kDdpOptFlagMuon : 0U) | (has_gpa_z ? kDdpOptFlagActorGpaZ : 0U);
    hdr.gen = static_cast<std::int64_t>(cur_gen);
    hdr.total_decisions = total_decisions;
    hdr.actor_opt_step = static_cast<std::int64_t>(actor_opt_step);
    hdr.privq_opt_step = static_cast<std::int64_t>(privq_opt_step);
    hdr.actor_total_numel = static_cast<U64>(actor.total_numel);
    hdr.actor_muon_numel = static_cast<U64>(actor.muon_numel);
    hdr.actor_adamw_numel = static_cast<U64>(actor.adamw_numel);
    hdr.privq_total_numel = static_cast<U64>(privq.total_numel);
    hdr.privq_muon_numel = static_cast<U64>(privq.muon_numel);
    hdr.privq_adamw_numel = static_cast<U64>(privq.adamw_numel);

    const Sz max_n = std::max(actor.total_numel, privq.total_numel);
    std::vector<float> h_buf(max_n);

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    DdpPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "v72 ddp save_opt_state: failed to open " + tmp_path + ": " + std::strerror(errno)
        );
    }
    auto write_dev_f32 = [&](const float* dev_ptr, Sz n, const char* tag) {
        if (n == 0U) {
            return;
        }
        ck(cudaMemcpy(h_buf.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost), tag);
        ddp_posix_write_all(guard.fd, h_buf.data(), n * sizeof(float), tmp_path);
    };
    try {
        ddp_posix_write_all(guard.fd, &hdr, sizeof(hdr), tmp_path);
        if (use_muon) {
            write_dev_f32(opt.a_muon->muon_m_f32, actor.muon_numel, "ddp opt save a_mm");
            write_dev_f32(opt.a_muon->adam_m_f32, actor.adamw_numel, "ddp opt save a_am");
            write_dev_f32(opt.a_muon->adam_v_f32, actor.adamw_numel, "ddp opt save a_av");
            write_dev_f32(opt.q_muon->muon_m_f32, privq.muon_numel, "ddp opt save q_mm");
            write_dev_f32(opt.q_muon->adam_m_f32, privq.adamw_numel, "ddp opt save q_am");
            write_dev_f32(opt.q_muon->adam_v_f32, privq.adamw_numel, "ddp opt save q_av");
        } else {
            write_dev_f32(opt.am, actor.total_numel, "ddp opt save a_m");
            write_dev_f32(opt.av, actor.total_numel, "ddp opt save a_v");
            write_dev_f32(opt.qm, privq.total_numel, "ddp opt save q_m");
            write_dev_f32(opt.qv, privq.total_numel, "ddp opt save q_v");
        }
        if (has_gpa_z) {
            write_dev_f32(opt.actor_gpa_z, actor.total_numel, "ddp opt save a_gpa_z");
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "v72 ddp save_opt_state: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

}  // namespace hydra3::v72::ddp
