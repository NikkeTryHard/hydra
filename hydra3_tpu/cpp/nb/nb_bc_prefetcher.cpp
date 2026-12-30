// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "nb_bc_helpers.hpp"

using namespace hydra3::tpu_nb;
#ifdef HYDRA3_HAS_BC_RUST
using hydra3::tpu_host::BcTpuManifestSummary;
using hydra3::tpu_host::BcTpuPrefetcher;
using hydra3::tpu_host::BcTpuPrefetcherConfig;
#endif

void bind_bc_prefetcher(nb::module_& m) {
#ifdef HYDRA3_HAS_BC_RUST
    m.attr("HAS_BC_RUST") = nb::bool_(true);

    nb::class_<BcTpuPrefetcher>(m, "BcTpuPrefetcher")
        .def(
            "__init__",
            [](BcTpuPrefetcher* self,
               const std::string& tables_dir,
               std::vector<std::string> train_dirs,
               std::vector<std::string> val_dirs,
               const std::string& manifest_cache,
               int batch_size,
               int wire_version,
               int max_events,
               int max_cands,
               std::int64_t reservoir_decisions,
               std::int64_t chunk_decisions,
               int rust_workers,
               int encode_workers,
               std::uint64_t seed,
               bool tenhou_00a9_only,
               bool privq_factorization_a,
               bool critic_subsample_kyoku,
               bool is_val,
               int epochs,
               bool drop_forced,
               int privq_batch_size,
               int augment_mode) {
                if (reservoir_decisions < 0) {
                    throw std::invalid_argument(
                        "BcTpuPrefetcher: reservoir_decisions must be >= 0"
                    );
                }
                if (chunk_decisions <= 0) {
                    throw std::invalid_argument("BcTpuPrefetcher: chunk_decisions must be > 0");
                }
                BcTpuPrefetcherConfig cfg{};
                cfg.tables_dir = tables_dir;
                cfg.train_dirs = std::move(train_dirs);
                cfg.val_dirs = std::move(val_dirs);
                cfg.manifest_cache = manifest_cache;
                cfg.batch_size = batch_size;
                cfg.wire_version = wire_version;
                cfg.max_events = max_events;
                cfg.max_cands = max_cands;
                cfg.reservoir_decisions = static_cast<std::size_t>(reservoir_decisions);
                cfg.chunk_decisions = static_cast<std::size_t>(chunk_decisions);
                cfg.rust_workers = rust_workers;
                cfg.encode_workers = encode_workers;
                cfg.seed = seed;
                cfg.tenhou_00a9_only = tenhou_00a9_only;
                cfg.privq_factorization_a = privq_factorization_a;
                cfg.critic_subsample_kyoku = critic_subsample_kyoku;
                cfg.is_val = is_val;
                cfg.epochs = epochs;
                cfg.drop_forced = drop_forced;
                cfg.privq_batch_size = privq_batch_size;
                cfg.augment_mode = augment_mode;
                nb::gil_scoped_release release;
                new (self) BcTpuPrefetcher(std::move(cfg));
            },
            nb::arg("tables_dir"),
            nb::arg("train_dirs"),
            nb::arg("val_dirs"),
            nb::arg("manifest_cache") = "",
            nb::arg("batch_size") = 8192,
            nb::arg("wire_version") = 6,
            nb::arg("max_events") = 72,
            nb::arg("max_cands") = 32,
            nb::arg("reservoir_decisions") = 2097152,
            nb::arg("chunk_decisions") = 65536,
            nb::arg("rust_workers") = 14,
            nb::arg("encode_workers") = 16,
            nb::arg("seed") = 742026ULL,
            nb::arg("tenhou_00a9_only") = true,
            nb::arg("privq_factorization_a") = true,
            nb::arg("critic_subsample_kyoku") = true,
            nb::arg("is_val") = false,
            nb::arg("epochs") = 1,
            nb::arg("drop_forced") = false,
            nb::arg("privq_batch_size") = 0,
            nb::arg("augment_mode") = 0
        )
        .def(
            "manifest_summary",
            [](const BcTpuPrefetcher& self) {
                const BcTpuManifestSummary s = self.manifest_summary();
                nb::dict d;
                d["train_games"] = nb::int_(s.train_games);
                d["val_games"] = nb::int_(s.val_games);
                return d;
            }
        )
        .def(
            "pop_batch",
            [](BcTpuPrefetcher& self) -> nb::object {
                int slot_id = -1;
                {
                    nb::gil_scoped_release release;
                    slot_id = self.pop_batch_slot();
                }
                if (slot_id < 0) {
                    return nb::none();
                }
                nb::dict d = bc_slot_to_dict(self, slot_id);
                d["cand_overflow_count"] = nb::int_(self.slot_cand_overflow(slot_id));
                return d;
            }
        )
        .def("release_slot", &BcTpuPrefetcher::release_slot, nb::arg("slot_id"))
        .def(
            "pop_privq_batch",
            [](BcTpuPrefetcher& self, bool wait) -> nb::object {
                int slot_id = -1;
                {
                    nb::gil_scoped_release release;
                    slot_id = self.pop_privq_batch_slot(wait);
                }
                if (slot_id < 0) {
                    return nb::none();
                }
                nb::dict d = bc_privq_slot_to_dict(self, slot_id);
                d["cand_overflow_count"] = nb::int_(self.privq_slot_cand_overflow(slot_id));
                return d;
            },
            nb::arg("wait") = false
        )
        .def("release_privq_slot", &BcTpuPrefetcher::release_privq_slot, nb::arg("slot_id"))
        .def("cand_overflow_total", &BcTpuPrefetcher::cand_overflow_total)
        .def(
            "close",
            [](BcTpuPrefetcher& self) {
                nb::gil_scoped_release release;
                self.close();
            }
        )
        .def(
            "__enter__",
            [](BcTpuPrefetcher& self) -> BcTpuPrefetcher& {
                return self;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](BcTpuPrefetcher& self, const nb::object&, const nb::object&, const nb::object&) {
                nb::gil_scoped_release release;
                self.close();
            }
        );
#else
    m.attr("HAS_BC_RUST") = nb::bool_(false);
#endif
}
