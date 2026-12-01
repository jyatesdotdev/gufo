#include "src/cli/serve/tp_serve.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stop_token>
#include <utility>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/tp_control.hpp"
#if defined(GUFO_HAS_TP2_CONTROL)
#include "src/cli/serve/tp_peer_store.hpp"
#endif

namespace gufo::cli {

void AddTpServeOptions(ArgParser& parser, TpCliOptions& opts) {
  parser.AddOption("", "--tp-world-size", "N",
                   "Qwen3.8-Flash-Next TP world size (1 or 2)", "TP2",
                   &opts.tp_world_size);
  parser.AddOption("", "--tp-rank", "N", "TP rank (0 or 1)", "TP2",
                   &opts.tp_rank);
  parser.AddOption("", "--tp-bootstrap-host", "HOST",
                   "Rank-1 address of the rank-0 RDMA bootstrap", "TP2",
                   &opts.tp_bootstrap_host);
  parser.AddOption("", "--tp-bootstrap-port", "N",
                   "TCP bootstrap port (default: 18515)", "TP2",
                   &opts.tp_bootstrap_port);
  parser.AddOption("", "--tp-control-port", "N",
                   "TCP worker control port (default: 18516)", "TP2",
                   &opts.tp_control_port);
  parser.AddOption("", "--tp-control-token", "TOKEN",
                   "Shared token for TP worker authentication", "TP2",
                   &opts.tp_control_token);
  parser.AddOption("", "--tp-device", "N", "HIP device index", "TP2",
                   &opts.tp_device);
  parser.AddOption("", "--tp-rdma-device", "NAME",
                   "RDMA device (default: the host's only one)", "TP2",
                   &opts.tp_rdma_device);
  parser.AddOption("", "--tp-rdma-port", "N", "RDMA device port (default: 1)",
                   "TP2", &opts.tp_rdma_port);
  parser.AddOption("", "--tp-gid-index", "N",
                   "RDMA GID index (default: 0 on InfiniBand, the port's "
                   "RoCE v2 GID on RoCE)",
                   "TP2", &opts.tp_gid_index);
}

bool PrepareTpConfig(const TpCliOptions& opts, server::TextTpConfig* out,
                     int* exit_code) {
  if (opts.tp_world_size != 1 && opts.tp_world_size != 2) {
    std::cerr << "Error: --tp-world-size must be 1 or 2\n";
    *exit_code = 2;
    return false;
  }
  if (opts.tp_world_size == 1 && opts.tp_rank != 0) {
    std::cerr << "Error: single-rank TP requires --tp-rank 0\n";
    *exit_code = 2;
    return false;
  }
  if (opts.tp_rank >= opts.tp_world_size) {
    std::cerr << "Error: --tp-rank must be less than --tp-world-size\n";
    *exit_code = 2;
    return false;
  }
  if (opts.IsRankOne() && opts.tp_bootstrap_host.empty()) {
    std::cerr << "Error: rank one requires --tp-bootstrap-host\n";
    *exit_code = 2;
    return false;
  }
  if (opts.tp_bootstrap_port == 0 || opts.tp_bootstrap_port > 65535 ||
      opts.tp_control_port == 0 || opts.tp_control_port > 65535 ||
      opts.tp_bootstrap_port == opts.tp_control_port ||
      opts.tp_device >
          static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
      opts.tp_rdma_port == 0 ||
      opts.tp_rdma_port > std::numeric_limits<std::uint8_t>::max() ||
      opts.tp_gid_index < -1 ||
      opts.tp_gid_index > std::numeric_limits<std::uint8_t>::max()) {
    std::cerr << "Error: invalid TP2 network/device options\n";
    *exit_code = 2;
    return false;
  }
  if (opts.IsTp() &&
      (opts.tp_control_token.empty() || opts.tp_control_token.size() > 4096)) {
    std::cerr << "Error: TP2 requires --tp-control-token\n";
    *exit_code = 2;
    return false;
  }

  server::TextTpConfig tp_config{
      .rank = opts.tp_rank,
      .world_size = opts.tp_world_size,
      .hip_device = opts.tp_device,
      .control = nullptr,
      .auth_token = opts.tp_control_token,
      .control_port = static_cast<std::uint16_t>(opts.tp_control_port),
      .bootstrap_host = opts.tp_bootstrap_host,
      .bootstrap_port = static_cast<std::uint16_t>(opts.tp_bootstrap_port),
      .rdma_device = opts.tp_rdma_device,
      .rdma_port = opts.tp_rdma_port,
      .gid_index = opts.tp_gid_index < 0
                       ? std::nullopt
                       : std::optional<std::uint32_t>(
                             static_cast<std::uint32_t>(opts.tp_gid_index)),
  };
  std::shared_ptr<server::TpControlChannel> tp_control;
#if defined(GUFO_HAS_TP2_CONTROL)
  if (opts.IsRankOne()) {
    // Rank 1 serves nothing and keeps nothing worth saving: stop at once on
    // SIGINT or SIGTERM, also while loading. As a container's PID 1 it would
    // otherwise ignore them.
    struct sigaction stop{};
    stop.sa_handler = [](int) { std::_Exit(0); };
    ::sigemptyset(&stop.sa_mask);
    (void)::sigaction(SIGTERM, &stop, nullptr);
    (void)::sigaction(SIGINT, &stop, nullptr);
  }
#endif
  if (opts.IsTp()) {
#ifdef GUFO_ENABLE_TP2_RDMA
    std::string tp_error;
    tp_control = opts.IsRankZero()
                     ? server::TpControlChannel::Listen(
                           static_cast<std::uint16_t>(opts.tp_control_port),
                           &tp_error)
                     : server::TpControlChannel::Connect(
                           opts.tp_bootstrap_host,
                           static_cast<std::uint16_t>(opts.tp_control_port),
                           &tp_error);
    if (!tp_control) {
      std::cerr << "Error creating TP2 worker control channel: " << tp_error
                << '\n';
      *exit_code = 1;
      return false;
    }
    // The ranks pair before each loads its model. A peer that exits during the
    // load restarts into a new pairing this rank would join only after its own
    // load failed at the handshake; exit now so the supervisor restarts this
    // rank into the peer's next bootstrap window.
    tp_control->WatchPeerUntilHandshake([](const std::string& reason) {
      server::Logger::Error(
          "tp", "event=tp_peer_lost phase=load action=exit reason=" + reason);
      std::cerr.flush();
      std::fflush(nullptr);
      std::_Exit(1);
    });
#else
    std::cerr << "Error: this build has no TP2 RDMA support\n";
    *exit_code = 2;
    return false;
#endif
  }
  tp_config.control = std::move(tp_control);
  *out = std::move(tp_config);
  return true;
}

TpPeerStoreWarmer::TpPeerStoreWarmer(
    const TpCliOptions& opts,
    const std::filesystem::path& cache_disk_directory,
    std::size_t cache_disk_bytes) {
#if defined(GUFO_HAS_TP2_CONTROL)
  // Rank 1 recovers its disk mirror after the model loads, one header read per
  // stored half, and rank 0's first request waits for that. Read them into the
  // page cache during the load instead; the thread stops and joins once the
  // load returns.
  if (opts.IsRankOne() && !cache_disk_directory.empty() &&
      cache_disk_bytes != 0) {
    thread_ = std::jthread(
        [directory = cache_disk_directory](const std::stop_token& stop) {
          const auto start = std::chrono::steady_clock::now();
          const auto files = server::TpPeerStore::WarmDisk(directory, stop);
          server::Logger::Info(
              "tp",
              "event=tp_peer_store_warmed files=" + std::to_string(files) +
                  " elapsed_ms=" +
                  std::to_string(
                      std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - start)
                          .count()) +
                  (stop.stop_requested() ? " stopped=1" : ""));
        });
  }
#else
  (void)opts;
  (void)cache_disk_directory;
  (void)cache_disk_bytes;
#endif
}

TpPeerStoreWarmer::~TpPeerStoreWarmer() { Stop(); }

void TpPeerStoreWarmer::Stop() {
#if defined(GUFO_HAS_TP2_CONTROL)
  thread_ = {};
#endif
}

bool RunTpWorkerIfRankOne(const TpCliOptions& opts,
                          server::InferenceBackend& backend, int* exit_code) {
#if defined(ENGINE_ENABLE_HIP)
  if (opts.IsRankOne()) {
    std::string worker_error;
    if (!backend.run_worker(&worker_error)) {
      // As rank 0 does on a lost pair, skip teardown: it could wait on an
      // exchange the peer never ends.
      server::Logger::Error("server",
                            "event=tp_worker_failed reason=" + worker_error);
      // Rank 0's disk entries may refer to halves still being written; the
      // writes touch only local files, so they cannot hang on the peer.
      if (!backend.flush_tp_store(std::chrono::seconds(5))) {
        server::Logger::Warn("tp", "event=tp_peer_store_flush_incomplete");
      }
      std::cerr.flush();
      std::fflush(nullptr);
      std::_Exit(1);
    }
    *exit_code = 0;
    return true;
  }
#else
  (void)opts;
  (void)backend;
  (void)exit_code;
#endif
  return false;
}

TpPairWatch::TpPairWatch(std::shared_ptr<server::InferenceBackend> backend) {
  if (backend == nullptr) {
    return;
  }
  // Rank 0 of a TP2 pair whose peer or link is gone fails every request, so it
  // exits for a supervisor to restart both ranks; rank 1 exits on its own.
  // Requests that already failed get a moment to deliver their errors. The exit
  // skips teardown, which could wait on an exchange the peer never ends.
  thread_ = std::thread([this, backend = std::move(backend)] {
    while (serving_.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const auto failure = backend->tp_failure();
      if (failure.empty()) {
        continue;
      }
      server::Logger::Error("server",
                            "event=tp_pair_lost action=exit reason=" + failure);
      std::this_thread::sleep_for(std::chrono::seconds(1));
      std::cerr.flush();
      std::fflush(nullptr);
      std::_Exit(1);
    }
  });
}

TpPairWatch::~TpPairWatch() { Stop(); }

void TpPairWatch::Stop() {
  serving_.store(false, std::memory_order_release);
  if (thread_.joinable()) {
    thread_.join();
  }
}

}  // namespace gufo::cli
