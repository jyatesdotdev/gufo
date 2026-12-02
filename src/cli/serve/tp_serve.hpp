#ifndef GUFO_CLI_SERVE_TP_SERVE_HPP_
#define GUFO_CLI_SERVE_TP_SERVE_HPP_

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>

#include "src/cli/arg_parser.hpp"
#include "src/serving/text/inference_backend.hpp"

namespace gufo::cli {

/// Command-line flags configuring TP2 paired inference for `gufo serve llm`.
struct TpCliOptions {
  std::uint32_t tp_rank = 0;
  std::uint32_t tp_world_size = 1;
  std::uint32_t tp_device = 0;
  std::string tp_rdma_device;
  std::uint32_t tp_rdma_port = 1;
  std::int64_t tp_gid_index = -1;
  std::uint32_t tp_bootstrap_port = 18515;
  std::uint32_t tp_control_port = 18516;
  std::string tp_bootstrap_host;
  std::string tp_control_token;

  [[nodiscard]] bool IsTp() const noexcept { return tp_world_size == 2; }
  [[nodiscard]] bool IsRankZero() const noexcept {
    return tp_world_size == 2 && tp_rank == 0;
  }
  [[nodiscard]] bool IsRankOne() const noexcept {
    return tp_world_size == 2 && tp_rank == 1;
  }
};

/// Registers all `--tp-*` options onto `parser`.
void AddTpServeOptions(ArgParser& parser, TpCliOptions& opts);

/// Validates TP2 CLI options, installs rank-1 signal handlers, establishes the
/// TP2 worker control channel when `--tp-world-size 2`, and fills `out`. On
/// error writes a diagnostic to stderr, sets `exit_code`, and returns false.
[[nodiscard]] bool PrepareTpConfig(const TpCliOptions& opts,
                                   server::TextTpConfig* out, int* exit_code);

/// Pre-warms rank 1's peer-store disk directory into the page cache while the
/// model loads; stops and joins in `Stop()` or on destruction.
class TpPeerStoreWarmer {
public:
  TpPeerStoreWarmer(const TpCliOptions& opts,
                    const std::filesystem::path& cache_disk_directory,
                    std::size_t cache_disk_bytes);
  ~TpPeerStoreWarmer();

  TpPeerStoreWarmer(const TpPeerStoreWarmer&) = delete;
  TpPeerStoreWarmer& operator=(const TpPeerStoreWarmer&) = delete;

  void Stop();

private:
#if defined(GUFO_HAS_TP2_CONTROL)
  std::jthread thread_;
#endif
};

/// If `opts` selects rank 1 of a TP2 pair, runs the worker loop until the
/// control channel closes and returns true with `exit_code = 0` (or exits
/// directly after flushing the peer store on worker failure).
[[nodiscard]] bool RunTpWorkerIfRankOne(const TpCliOptions& opts,
                                        server::InferenceBackend& backend,
                                        int* exit_code);

/// Watches `backend->tp_failure()` on rank 0 while the HTTP server runs and
/// exits the process if the peer or RDMA link is lost.
class TpPairWatch {
public:
  explicit TpPairWatch(std::shared_ptr<server::InferenceBackend> backend);
  ~TpPairWatch();

  TpPairWatch(const TpPairWatch&) = delete;
  TpPairWatch& operator=(const TpPairWatch&) = delete;

  void Stop();

private:
  std::atomic<bool> serving_{true};
  std::thread thread_;
};

}  // namespace gufo::cli

#endif  // GUFO_CLI_SERVE_TP_SERVE_HPP_
