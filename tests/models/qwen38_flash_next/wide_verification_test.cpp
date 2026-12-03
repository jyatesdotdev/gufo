// A wide copy verification (Executor::ForwardWide) must give every row the
// logits of consecutive verification passes of at most eight rows, and a
// rollback to any kept prefix must continue exactly as those passes cut back
// at the same token. A small synthetic model keeps the production layer
// geometry and weight formats (Q8_0 projections, Q4_K/Q5_1 experts, BF16
// indexer, F16 router, PLE and the Q8_0 MTP block) with four trunk layers
// and a reduced vocabulary and expert count, so no model file is loaded.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/platform/os/fs.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

using core::GgmlType;

struct DeviceModelTestAccess {
  DeviceModel& model;
  std::uint64_t state;

  std::uint64_t Next() {
    // splitmix64
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Uniform() {  // [-1, 1)
    return static_cast<float>(Next() >> 40) / 8388608.0F - 1.0F;
  }

  void* Upload(const std::vector<std::uint8_t>& bytes) {
    void* p = nullptr;
    constexpr std::size_t kTail = 4096;
    if (hipMalloc(&p, bytes.size() + kTail) != hipSuccess ||
        hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(p) + bytes.size(), 0, kTail) !=
            hipSuccess)
      throw std::runtime_error("synthetic weight upload failed");
    model.allocations_.push_back(p);
    return p;
  }
  static void PutHalf(std::uint8_t* dst, float value) {
    const auto h = static_cast<_Float16>(value);
    std::memcpy(dst, &h, 2);
  }

  DeviceTensor Make(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    std::vector<std::uint8_t> bytes, std::uint32_t experts) {
    DeviceTensor t;
    t.data = Upload(bytes);
    t.type = type;
    t.rows = rows;
    t.cols = cols;
    t.experts = experts;
    if (type == GgmlType::kF16 || type == GgmlType::kBF16)
      model.max_half_cols_ = std::max<std::size_t>(model.max_half_cols_, cols);
    if (type == GgmlType::kQ8_0 && experts == 1)
      model.max_q8_cols_ = std::max<std::size_t>(model.max_q8_cols_, cols);
    return t;
  }
  DeviceTensor F32(std::uint32_t rows, std::uint32_t cols, float center,
                   float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 4);
    for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
      const float v = center + spread * Uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return Make(GgmlType::kF32, rows, cols, std::move(bytes), 1);
  }
  DeviceTensor Half(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 2);
    for (std::size_t i = 0; i < bytes.size() / 2; ++i) {
      const float v = spread * Uniform();
      if (type == GgmlType::kF16) {
        PutHalf(bytes.data() + 2 * i, v);
      } else {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const auto bf = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(bytes.data() + 2 * i, &bf, 2);
      }
    }
    return Make(type, rows, cols, std::move(bytes), 1);
  }
  /// Uniform int8 quants have a standard deviation of about 73.
  DeviceTensor Q8(std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t experts = 1, float spread = 0.0F) {
    if (spread == 0.0F)
      spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      PutHalf(block, spread / 73.0F * (1.0F + 0.25F * Uniform()));
      for (int j = 0; j < 32; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[2 + j + k] = static_cast<std::uint8_t>(
              std::max<std::int8_t>(static_cast<std::int8_t>(bits), -127));
      }
    }
    return Make(GgmlType::kQ8_0, rows, cols, std::move(bytes), experts);
  }
  /// Random 6-bit scales and minimums; dmin = 7.5 d centres the weights.
  DeviceTensor Q4K(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 260.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 144);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 144;
      PutHalf(block, d);
      PutHalf(block + 2, 7.5F * d);
      for (int j = 4; j < 144; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 144; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ4_K, rows, cols, std::move(bytes), experts);
  }
  DeviceTensor Q51(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 9.2F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 24);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 24;
      PutHalf(block, d);
      PutHalf(block + 2, -15.5F * d);
      for (int j = 4; j < 24; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 24; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ5_1, rows, cols, std::move(bytes), experts);
  }

  DeviceMixer Mixer(const Config& c, bool inject, bool q8_inject) {
    DeviceMixer m;
    m.norm = F32(1, c.HcDim(), 1.0F, 0.1F);
    m.down = Q8(c.hc_low_rank, c.HcDim());
    m.up = Q8(c.HcDim(), c.hc_low_rank);
    if (inject)
      m.inject = q8_inject ? Q8(c.hc_count, c.HcDim())
                           : F32(c.hc_count, c.HcDim(), 0.0F, 0.01F);
    return m;
  }
  void Ffn(const Config& c, DeviceLayer& l, bool q8_experts) {
    const auto e = c.num_experts;
    l.router = Half(GgmlType::kF16, e + 1, c.hidden_size, 0.05F);
    if (q8_experts) {
      l.ffn_gate_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q8(c.hidden_size, c.expert_ff, e);
    } else {
      l.ffn_gate_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q51(c.hidden_size, c.expert_ff, e);
    }
    l.shexp_gate = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_up = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_down = Q8(c.hidden_size, c.shared_expert_ff);
  }
  void Attention(const Config& c, DeviceLayer& l) {
    l.attn_qkv =
        Q8(2 * c.AttentionQDim() + 2 * c.AttentionKvDim(), c.hidden_size);
    l.attn_out = Q8(c.hidden_size, c.AttentionQDim());
    l.attn_q_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.attn_k_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.indexer_q = Half(GgmlType::kBF16, c.indexer_heads * c.indexer_head_dim,
                       c.hidden_size, 0.05F);
    l.indexer_k =
        Half(GgmlType::kBF16, c.indexer_head_dim, c.hidden_size, 0.05F);
    l.indexer_q_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
    l.indexer_k_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
  }

  static std::unique_ptr<DeviceModel> Build(const Config& c) {
    std::unique_ptr<DeviceModel> m(new DeviceModel());
    DeviceModelTestAccess b{*m, 0x5EED};
    m->config_ = c;
    // One host: every trunk layer and the draft block compute all heads.
    const MixerHeads all = MixerHeads::All(c);
    if (all.SsmKeyDim() != c.SsmKeyDim() ||
        all.SsmValueDim() != c.SsmValueDim() ||
        all.SsmConvChannels() != c.SsmConvChannels() ||
        all.AttentionQDim() != c.AttentionQDim() ||
        all.AttentionKvDim() != c.AttentionKvDim()) {
      throw std::runtime_error("MixerHeads::All does not match Config");
    }
    m->trunk_heads_ = all;
    m->token_embd_ = b.Q8(c.vocab_size, c.hidden_size, 1, 0.05F);
    m->output_ = b.Q8(c.vocab_size, c.hidden_size);
    m->output_bytes_ = std::size_t{c.vocab_size} * (c.hidden_size / 32 * 34);
    m->hc_head_ = b.Mixer(c, false, false);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      DeviceLayer l;
      l.linear = c.IsLinearLayer(il);
      l.heads = all;
      l.hc_attn = b.Mixer(c, true, false);
      l.hc_ffn = b.Mixer(c, true, false);
      if (l.linear) {
        l.ssm_in = b.Q8(c.SsmConvChannels() + c.SsmValueDim(), c.hidden_size);
        l.ssm_alpha_beta =
            b.Half(GgmlType::kF16, 2 * c.ssm_num_v_heads, c.hidden_size, 0.05F);
        l.ssm_conv1d =
            b.F32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.5F);
        l.ssm_dt = b.F32(1, c.ssm_num_v_heads, 0.5F, 0.5F);
        l.ssm_a = b.F32(1, c.ssm_num_v_heads, -1.25F, 0.75F);
        l.ssm_norm = b.F32(1, c.ssm_head_dim, 1.0F, 0.1F);
        l.ssm_out = b.Q8(c.hidden_size, c.SsmValueDim());
      } else {
        b.Attention(c, l);
      }
      if (c.IsPleLayer(il)) {
        l.ple_key = b.Q8(c.HcDim(), c.PleEmbeddingDim());
        l.ple_value = b.Q8(c.hidden_size, c.PleEmbeddingDim());
        l.ple_norm_key = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_query = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_conv = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_conv1d = b.F32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.5F);
      }
      b.Ffn(c, l, il == 2);  // one Q8_0 expert layer, as the artifact has
      m->layers_.push_back(l);
    }
    DeviceLayer& mtp = m->mtp_;
    mtp.heads = all;
    mtp.hc_attn = b.Mixer(c, true, true);
    mtp.hc_ffn = b.Mixer(c, true, true);
    b.Attention(c, mtp);
    b.Ffn(c, mtp, true);
    mtp.nextn_enorm = b.F32(1, c.hidden_size, 1.0F, 0.1F);
    mtp.nextn_hnorm = b.F32(1, c.HcDim(), 1.0F, 0.1F);
    mtp.nextn_fc_embedding = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_fc_hidden = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_head = b.Mixer(c, false, false);
    m->has_mtp_ = true;
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error("synthetic model upload failed");
    return m;
  }

  static std::unique_ptr<DeviceModel> UploadShardsForTest(
      const ModelWeights& weights, const MtpWeights* mtp,
      std::vector<gufo::core::GgufMappedRegion> shards,
      std::uint32_t trunk_shards, std::string* error_msg,
      const distributed::TpPartition* partition,
      Communicator* communicator = nullptr) {
    return DeviceModel::UploadShards(weights, mtp, std::move(shards),
                                     trunk_shards, nullptr, error_msg,
                                     partition, communicator);
  }

  static void VerifyEqual(const DeviceModel& a, const DeviceModel& b) {
    const auto eq_tensor = [](const DeviceTensor& x, const DeviceTensor& y,
                              std::string_view label) {
      if (x.empty() != y.empty() || x.type != y.type || x.cols != y.cols ||
          x.rows != y.rows || x.experts != y.experts) {
        throw std::runtime_error("tensor shape/type mismatch: " +
                                 std::string(label));
      }
      if (x.empty()) {
        return;
      }
      TensorRef ref;
      ref.type = x.type;
      ref.cols = x.cols;
      ref.rows = x.rows;
      ref.experts = x.experts;
      const std::size_t n = ref.SizeBytes();
      std::vector<std::uint8_t> hx(n), hy(n);
      if (hipMemcpy(hx.data(), x.data, n, hipMemcpyDeviceToHost) !=
              hipSuccess ||
          hipMemcpy(hy.data(), y.data, n, hipMemcpyDeviceToHost) !=
              hipSuccess) {
        throw std::runtime_error("tensor download failed: " +
                                 std::string(label));
      }
      if (std::memcmp(hx.data(), hy.data(), n) != 0) {
        throw std::runtime_error("tensor payload mismatch: " +
                                 std::string(label));
      }
    };
    const auto eq_mixer = [&](const DeviceMixer& x, const DeviceMixer& y,
                              std::string_view p) {
      eq_tensor(x.norm, y.norm, std::string(p) + ".norm");
      eq_tensor(x.down, y.down, std::string(p) + ".down");
      eq_tensor(x.up, y.up, std::string(p) + ".up");
      eq_tensor(x.inject, y.inject, std::string(p) + ".inject");
    };
    const auto eq_layer = [&](const DeviceLayer& x, const DeviceLayer& y,
                              std::string_view p) {
      if (x.linear != y.linear || x.mixer_split != y.mixer_split ||
          x.shexp_split != y.shexp_split) {
        throw std::runtime_error("layer flags mismatch: " + std::string(p));
      }
      eq_mixer(x.hc_attn, y.hc_attn, std::string(p) + ".hc_attn");
      eq_mixer(x.hc_ffn, y.hc_ffn, std::string(p) + ".hc_ffn");
      eq_tensor(x.ssm_qkv, y.ssm_qkv, std::string(p) + ".ssm_qkv");
      eq_tensor(x.ssm_gate, y.ssm_gate, std::string(p) + ".ssm_gate");
      eq_tensor(x.ssm_conv1d, y.ssm_conv1d, std::string(p) + ".ssm_conv1d");
      eq_tensor(x.ssm_dt, y.ssm_dt, std::string(p) + ".ssm_dt");
      eq_tensor(x.ssm_a, y.ssm_a, std::string(p) + ".ssm_a");
      eq_tensor(x.ssm_norm, y.ssm_norm, std::string(p) + ".ssm_norm");
      eq_tensor(x.ssm_out, y.ssm_out, std::string(p) + ".ssm_out");
      eq_tensor(x.ssm_in, y.ssm_in, std::string(p) + ".ssm_in");
      eq_tensor(x.ssm_alpha_beta, y.ssm_alpha_beta,
                std::string(p) + ".ssm_alpha_beta");
      eq_tensor(x.attn_q, y.attn_q, std::string(p) + ".attn_q");
      eq_tensor(x.attn_k, y.attn_k, std::string(p) + ".attn_k");
      eq_tensor(x.attn_v, y.attn_v, std::string(p) + ".attn_v");
      eq_tensor(x.attn_out, y.attn_out, std::string(p) + ".attn_out");
      eq_tensor(x.attn_q_norm, y.attn_q_norm, std::string(p) + ".attn_q_norm");
      eq_tensor(x.attn_k_norm, y.attn_k_norm, std::string(p) + ".attn_k_norm");
      eq_tensor(x.indexer_q, y.indexer_q, std::string(p) + ".indexer_q");
      eq_tensor(x.indexer_k, y.indexer_k, std::string(p) + ".indexer_k");
      eq_tensor(x.indexer_q_norm, y.indexer_q_norm,
                std::string(p) + ".indexer_q_norm");
      eq_tensor(x.indexer_k_norm, y.indexer_k_norm,
                std::string(p) + ".indexer_k_norm");
      eq_tensor(x.attn_qkv, y.attn_qkv, std::string(p) + ".attn_qkv");
      eq_tensor(x.ple_key, y.ple_key, std::string(p) + ".ple_key");
      eq_tensor(x.ple_value, y.ple_value, std::string(p) + ".ple_value");
      eq_tensor(x.ple_norm_key, y.ple_norm_key,
                std::string(p) + ".ple_norm_key");
      eq_tensor(x.ple_norm_query, y.ple_norm_query,
                std::string(p) + ".ple_norm_query");
      eq_tensor(x.ple_norm_conv, y.ple_norm_conv,
                std::string(p) + ".ple_norm_conv");
      eq_tensor(x.ple_conv1d, y.ple_conv1d, std::string(p) + ".ple_conv1d");
      eq_tensor(x.router, y.router, std::string(p) + ".router");
      eq_tensor(x.ffn_gate_exps, y.ffn_gate_exps,
                std::string(p) + ".ffn_gate_exps");
      eq_tensor(x.ffn_up_exps, y.ffn_up_exps, std::string(p) + ".ffn_up_exps");
      eq_tensor(x.ffn_down_exps, y.ffn_down_exps,
                std::string(p) + ".ffn_down_exps");
      eq_tensor(x.shexp_gate, y.shexp_gate, std::string(p) + ".shexp_gate");
      eq_tensor(x.shexp_up, y.shexp_up, std::string(p) + ".shexp_up");
      eq_tensor(x.shexp_down, y.shexp_down, std::string(p) + ".shexp_down");
      eq_tensor(x.nextn_enorm, y.nextn_enorm, std::string(p) + ".nextn_enorm");
      eq_tensor(x.nextn_hnorm, y.nextn_hnorm, std::string(p) + ".nextn_hnorm");
      eq_tensor(x.nextn_fc_embedding, y.nextn_fc_embedding,
                std::string(p) + ".nextn_fc_embedding");
      eq_tensor(x.nextn_fc_hidden, y.nextn_fc_hidden,
                std::string(p) + ".nextn_fc_hidden");
      eq_mixer(x.nextn_head, y.nextn_head, std::string(p) + ".nextn_head");
    };
    if (a.resident_bytes() != b.resident_bytes() ||
        a.max_half_cols() != b.max_half_cols() ||
        a.max_q8_cols() != b.max_q8_cols() ||
        a.layers().size() != b.layers().size() || a.has_mtp() != b.has_mtp()) {
      throw std::runtime_error("DeviceModel metadata/bytes mismatch");
    }
    eq_tensor(a.token_embd(), b.token_embd(), "token_embd");
    eq_tensor(a.output(), b.output(), "output");
    eq_mixer(a.hc_head(), b.hc_head(), "hc_head");
    for (std::size_t i = 0; i < a.layers().size(); ++i) {
      eq_layer(a.layers()[i], b.layers()[i], "layer." + std::to_string(i));
    }
    if (a.has_mtp()) {
      eq_layer(a.mtp(), b.mtp(), "mtp");
    }
  }
};

// Test-only access: production has no switch for disabling graphs or overlap.
struct ExecutorTestAccess {
  static void EagerNext(Session& session) { session.warmed_.clear(); }
  static std::size_t Graphs(const Session& session) {
    return session.graphs_.size();
  }
  static bool Capturing(const Executor& exec) { return exec.capturing_; }
  /// Forces a decode layout; returns the one Create calibrated.
  static bool SetDecodeOverlap(const Executor& exec, bool overlap) {
    return std::exchange(const_cast<Executor&>(exec).decode_overlap_, overlap);
  }
  static void RequireIdle(const Executor& exec) {
    for (const auto stream : {exec.stream_, exec.side_stream_}) {
      hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone)
        throw std::runtime_error("failed pass left a HIP capture active");
    }
    if (exec.capturing_ || exec.side_pending_)
      throw std::runtime_error("failed pass left capture or side work pending");
  }
  static void PoisonShared(const Executor& exec, std::uint32_t rows) {
    if (hipMemsetAsync(exec.s_.shexp_out, 0xff,
                       std::size_t{rows} * exec.config().hidden_size * 4,
                       exec.stream_) != hipSuccess)
      throw std::runtime_error("shared-expert poison failed");
  }
  static void CheckMoeCapture(const Executor& exec, std::uint32_t rows,
                              bool throw_in_capture = false) {
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 128, &error);
    if (!session)
      throw std::runtime_error(error);
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count);
    for (std::size_t i = 0; i < count; ++i)
      input[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
    if (hipMemcpy(exec.s_.mixed, input.data(), count * 4,
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("MoE input upload failed");
    bool checked = false;
    const auto body = [&] {
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      if (!exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                    exec.s_.block_out, rows, &error))
        throw std::runtime_error(error);
      if (exec.capturing_) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(exec.side_stream_, &status) != hipSuccess ||
            status != (rows <= 8 && exec.decode_overlap_
                           ? hipStreamCaptureStatusActive
                           : hipStreamCaptureStatusNone))
          throw std::runtime_error("unexpected MoE overlap shape");
        checked = true;
        if (throw_in_capture)
          throw std::runtime_error("injected capture failure");
      }
      return true;
    };
    const auto read = [&](std::vector<float>& out) {
      if (hipStreamSynchronize(exec.stream_) != hipSuccess ||
          hipMemcpy(out.data(), exec.s_.block_out, count * 4,
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("MoE output download failed");
    };
    // The first pass warms the shape eagerly; the second captures and
    // launches; the third replays. Comparing the eager and replayed block
    // output catches a graph that dropped the shared expert, which poisoning
    // its scratch makes visible.
    constexpr std::uint64_t key = std::uint64_t{1} << 63;
    std::vector<float> expected(count), actual(count);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(expected);
    const auto main = exec.stream_;
    bool threw = false;
    try {
      if (!exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error(error);
    } catch (const std::runtime_error& e) {
      if (!throw_in_capture ||
          std::string_view(e.what()) != "injected capture failure")
        throw;
      threw = true;
    }
    if (!checked || threw != throw_in_capture || exec.stream_ != main)
      throw std::runtime_error("capture failure was not exercised or restored");
    RequireIdle(exec);
    if (throw_in_capture) {
      throw_in_capture = false;
      if (Graphs(*session) != 0 ||
          !exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error("capture did not recover after exception");
    }
    if (Graphs(*session) != 1)
      throw std::runtime_error("MoE capture did not install a usable graph");
    PoisonShared(exec, rows);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(actual);
    if (std::memcmp(expected.data(), actual.data(), count * 4) != 0)
      throw std::runtime_error("MoE graph replay changed the block output");
    RequireIdle(exec);
  }
};

}  // namespace gufo::models::qwen38_flash_next::rocm

namespace {

namespace qfn = gufo::models::qwen38_flash_next;
namespace rocm = qfn::rocm;
using rocm::Executor;
using rocm::Session;

qfn::Config SyntheticConfig() {
  qfn::Config c;
  c.num_layers = 4;  // three DeltaNet layers, then attention
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 2560;
  c.vocab_size = 8192;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_heads = 24;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  c.num_experts = 16;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;  // after layer 0: graphs split into prefix and suffix
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 8191;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = 16 * 1024;
  return c;
}

[[noreturn]] void Throw(const std::string& what, const std::string& error) {
  throw std::runtime_error(what + ": " + error);
}

std::int32_t Argmax(std::span<const float> row) {
  return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                   row.begin());
}

void RequireExact(std::span<const float> expected,
                  std::span<const float> actual, const std::string& what) {
  const auto finite = [](float v) { return std::isfinite(v); };
  if (expected.size() != actual.size() ||
      !std::all_of(expected.begin(), expected.end(), finite) ||
      !std::all_of(actual.begin(), actual.end(), finite) ||
      std::memcmp(expected.data(), actual.data(), expected.size_bytes()) != 0)
    throw std::runtime_error(what);
}

// Each width warms, captures and replays twice with different token histories.
// Poisoning the shared output prevents an earlier eager/reference pass from
// concealing a graph that omits the shared expert. The oracle is forced eager
// without adding a production dispatch switch.
void DecodeGraphChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto& c = exec.config();
  std::string error;
  // Both decode layouts must replay exactly, whichever one Create picked.
  const bool calibrated = Access::SetDecodeOverlap(exec, false);
  std::cout << "calibrated decode overlap=" << calibrated << '\n';
  for (const bool overlap : {false, true}) {
    Access::SetDecodeOverlap(exec, overlap);
    for (const auto prompt_size : {4U, c.indexer_top_k + 8}) {
      for (std::uint32_t width = 1; width <= 8; ++width) {
        auto eager = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        128, &error);
        auto replay = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                         128, &error);
        if (!eager || !replay)
          Throw("graph sessions", error);
        std::vector<std::int32_t> prompt(prompt_size);
        for (std::uint32_t i = 0; i < prompt_size; ++i)
          prompt[i] = static_cast<std::int32_t>((i * 17 + 3) % c.vocab_size);
        for (auto* session : {eager.get(), replay.get()}) {
          if (!exec.Forward(*session, prompt, 0, nullptr,
                            Executor::ForwardMode::kPrefill, &error))
            Throw("graph prefill", error);
        }
        std::size_t graphs = 0;
        for (std::uint32_t pass = 0; pass < 4; ++pass) {
          std::vector<std::int32_t> tokens(width);
          for (std::uint32_t i = 0; i < width; ++i)
            tokens[i] = static_cast<std::int32_t>(
                (pass * 53 + i * 23 + prompt_size) % c.vocab_size);
          std::vector<float> expected(std::size_t{width} * c.vocab_size);
          std::vector<float> actual(expected.size());
          const auto mode = width == 1 ? Executor::ForwardMode::kDecode
                                       : Executor::ForwardMode::kVerify;
          Access::EagerNext(*eager);
          if (!exec.Forward(*eager, tokens, width, expected.data(), mode,
                            &error))
            Throw("eager graph oracle", error);
          Access::PoisonShared(exec, width);
          if (!exec.Forward(*replay, tokens, width, actual.data(), mode,
                            &error))
            Throw("graph candidate", error);
          RequireExact(
              expected, actual,
              "eager/replay logits differ: width=" + std::to_string(width) +
                  " pass=" + std::to_string(pass));
          const auto count = Access::Graphs(*replay);
          if ((pass == 0 && count != 0) || (pass == 1 && count == 0) ||
              (pass > 1 && count != graphs))
            throw std::runtime_error("fixture did not warm/capture/replay");
          graphs = count;
        }
        std::cout << "decode graph width=" << width
                  << " sparse=" << (prompt_size > c.indexer_top_k)
                  << " overlap=" << overlap << " eager/replay logits exact\n";
      }
    }
    for (const auto rows : {1U, 8U, 9U, 32U})
      Access::CheckMoeCapture(exec, rows);
    Access::CheckMoeCapture(exec, 1, true);
  }

  // Cancel the suffix capture after at least one layer has recorded MoE side
  // work (the overlapped layout is still forced). Prefix capture and
  // eager-before-capture execution stay enabled.
  auto failed =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  auto peer =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  if (!failed || !peer)
    Throw("capture cancellation sessions", error);
  const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
  std::vector<float> expected(c.vocab_size), actual(c.vocab_size);
  const std::int32_t token = 23;
  if (!exec.Forward(*failed, prompt, 0, nullptr,
                    Executor::ForwardMode::kPrefill, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("capture cancellation warmup", error);
  unsigned captured_checks = 0;
  failed->SetCancellationCheck(
      [&] { return Access::Capturing(exec) && ++captured_checks == 3; });
  if (exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                   Executor::ForwardMode::kDecode, &error) ||
      captured_checks != 3)
    throw std::runtime_error("fixture did not cancel during capture");
  Access::RequireIdle(exec);
  failed->SetCancellationCheck({});
  failed->Reset();
  for (auto* session : {peer.get(), failed.get()}) {
    if (!exec.Forward(*session, prompt, 0, nullptr,
                      Executor::ForwardMode::kPrefill, &error))
      Throw("post-cancellation prefill", error);
  }
  if (!exec.Forward(*peer, std::span(&token, 1), 1, expected.data(),
                    Executor::ForwardMode::kDecode, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("post-cancellation decode", error);
  RequireExact(expected, actual, "cancelled capture changed reused executor");
  Access::RequireIdle(exec);
  Access::SetDecodeOverlap(exec, calibrated);
  std::cout << "capture exception/cancellation recovery exact\n";
}

/// A wide copy verification (ForwardWide) must give every row the logits of
/// consecutive verification passes of at most eight rows, and a rollback to
/// any kept prefix must continue exactly as those passes cut back at the
/// same token. Chains cross segment boundaries, end mid-segment and, from
/// the longer prompt, cross the sparse attention budget.
int WideChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  int failures = 0;
  const auto prefill = [&](std::uint32_t length) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 2304, &error);
    if (!session)
      Throw("wide session", error);
    std::vector<std::int32_t> prompt(length);
    for (std::uint32_t t = 0; t < length; ++t)
      prompt[t] =
          static_cast<std::int32_t>((t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    if (!exec.Forward(*session, prompt, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("wide prefill", error);
    return session;
  };
  // Three decode steps after the kept prefix, greedy from its last row.
  const auto continue_from = [&](Session& session, std::int32_t token) {
    std::vector<float> out;
    std::vector<float> logits(vocab);
    for (int step = 0; step < 3; ++step) {
      if (!exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("wide continuation", error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = Argmax(logits);
    }
    return out;
  };
  for (const std::uint32_t prompt : {300U, 2030U}) {
    for (const std::uint32_t n : {64U, 20U, 9U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>((t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {n, 1U, 7U, 8U, 9U, 16U, 17U, 40U, 56U, 57U, n - 1}) {
        if (keep == 0 || keep > n)
          continue;
        auto wide = prefill(prompt);
        std::vector<float> wide_rows(std::size_t{n} * vocab);
        if (!exec.ForwardWide(*wide, chain, &error) ||
            !exec.SelectBatchLogits(0, n, wide_rows.data(), &error))
          Throw("wide verification", error);
        if (keep < n && !exec.Rollback(*wide, keep, &error))
          Throw("wide rollback", error);
        // Consecutive passes of at most eight rows, the one holding the
        // last kept token cut back to it.
        auto reference = prefill(prompt);
        std::vector<float> rows;
        for (std::uint32_t first = 0; first < keep; first += 8) {
          const auto count = std::min(8U, n - first);
          std::vector<float> logits(std::size_t{count} * vocab);
          if (!exec.Forward(
                  *reference,
                  std::span<const std::int32_t>(chain).subspan(first, count),
                  count, logits.data(), Executor::ForwardMode::kVerify,
                  &error) ||
              !exec.Rollback(*reference, std::min(count, keep - first), &error))
            Throw("reference verification", error);
          rows.insert(rows.end(), logits.begin(), logits.end());
        }
        const bool same_rows =
            std::memcmp(
                rows.data(), wide_rows.data(),
                std::min(rows.size(), wide_rows.size()) * sizeof(float)) == 0;
        const auto next = Argmax(std::span<const float>(wide_rows).subspan(
            std::size_t{keep - 1} * vocab, vocab));
        const bool same_state =
            wide->position() == reference->position() &&
            continue_from(*wide, next) == continue_from(*reference, next);
        std::cout << "wide prompt=" << prompt << " rows=" << n
                  << " keep=" << keep << ": logits "
                  << (same_rows ? "exact" : "DIFFER") << ", continuation "
                  << (same_state ? "exact" : "DIFFERS") << '\n';
        failures += !same_rows + !same_state;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

void CheckWeightUploadCopyColumns(const std::filesystem::path& dir) {
  constexpr std::size_t kRows = 200;
  constexpr std::size_t kRowBytes = 1024;
  const auto path = dir / "columns.bin";
  std::vector<std::uint8_t> raw(kRows * kRowBytes);
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < kRowBytes; ++c) {
      raw[r * kRowBytes + c] =
          static_cast<std::uint8_t>((r * 37 + c * 13 + 7) & 0xFFU);
    }
  }
  {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
    if (!out) {
      throw std::runtime_error("column fixture write failed");
    }
  }
  const auto fd = gufo::platform::OpenReadFile(path);
  if (!gufo::platform::FileValid(fd)) {
    throw std::runtime_error("column fixture open failed");
  }
  struct FdGuard {
    gufo::platform::PlatformFile f;
    ~FdGuard() { gufo::platform::CloseFile(f); }
  } guard{fd};

  const gufo::core::GgufMappedRegion region{raw.data(), raw.size(), fd};
  std::string error;
  auto stager = gufo::hip::WeightUpload::Create({&region, 1}, &error);
  if (!stager) {
    Throw("WeightUpload::Create", error);
  }
  const std::vector<gufo::hip::WeightUpload::ColumnRange> local_ranges{
      {64, 192}, {512, 256}};
  const std::vector<gufo::hip::WeightUpload::ColumnRange> peer_ranges{
      {256, 256}};
  constexpr std::size_t kLocalRow = 448;
  constexpr std::size_t kPeerRow = 256;
  struct DevBuf {
    std::uint8_t* ptr{nullptr};
    explicit DevBuf(std::size_t bytes) {
      if (hipMalloc(reinterpret_cast<void**>(&ptr), bytes) != hipSuccess) {
        throw std::runtime_error(
            "hipMalloc failed in CheckWeightUploadCopyColumns");
      }
    }
    ~DevBuf() {
      if (ptr != nullptr) {
        (void)hipFree(ptr);
      }
    }
  };
  DevBuf dev_local(kRows * kLocalRow);
  DevBuf dev_peer(kRows * kPeerRow);
  if (!stager->CopyColumns(0, 0, kRows, kRowBytes, local_ranges, dev_local.ptr,
                           &error, peer_ranges, dev_peer.ptr) ||
      !stager->Finish(&error)) {
    Throw("WeightUpload::CopyColumns", error);
  }
  std::vector<std::uint8_t> host_local(kRows * kLocalRow);
  std::vector<std::uint8_t> host_peer(kRows * kPeerRow);
  if (hipMemcpy(host_local.data(), dev_local.ptr, host_local.size(),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(host_peer.data(), dev_peer.ptr, host_peer.size(),
                hipMemcpyDeviceToHost) != hipSuccess) {
    throw std::runtime_error("column result download failed");
  }
  for (std::size_t r = 0; r < kRows; ++r) {
    if (std::memcmp(host_local.data() + r * kLocalRow,
                    raw.data() + r * kRowBytes + 64, 192) != 0 ||
        std::memcmp(host_local.data() + r * kLocalRow + 192,
                    raw.data() + r * kRowBytes + 512, 256) != 0 ||
        std::memcmp(host_peer.data() + r * kPeerRow,
                    raw.data() + r * kRowBytes + 256, 256) != 0) {
      throw std::runtime_error("CopyColumns payload mismatch at row " +
                               std::to_string(r));
    }
  }
  std::cout << "WeightUpload::CopyColumns exact\n";
}

struct MockBulkPair {
  struct Slot {
    bool ready{false};
    const void* send_data{nullptr};
    std::size_t send_bytes{0};
    void* recv_data{nullptr};
    std::size_t recv_bytes{0};
    hipStream_t stream{nullptr};
  };
  std::mutex mu;
  std::condition_variable cv;
  std::array<Slot, 2> slots{};
  std::size_t copy_done{0};
  std::size_t round{0};
  bool aborted{false};
};

class MockBulkCommunicator final : public rocm::Communicator {
public:
  MockBulkCommunicator(std::uint32_t rank, std::shared_ptr<MockBulkPair> pair)
      : rank_(rank), pair_(std::move(pair)) {}

  [[nodiscard]] std::uint32_t rank() const noexcept override { return rank_; }
  [[nodiscard]] std::uint32_t world_size() const noexcept override { return 2; }
  [[nodiscard]] bool BeginOperation(std::uint64_t, std::string*) override {
    return true;
  }
  [[nodiscard]] bool EndOperation(std::uint64_t, std::string*) override {
    return true;
  }
  [[nodiscard]] const float* ExchangePartial(const float*, std::size_t,
                                             hipStream_t,
                                             std::string* error) override {
    if (error != nullptr)
      *error = "unused";
    return nullptr;
  }
  [[nodiscard]] bool StartPartial(const float*, std::size_t, hipStream_t,
                                  std::string* error) override {
    if (error != nullptr)
      *error = "unused";
    return false;
  }
  [[nodiscard]] const float* FinishPartial(std::size_t,
                                           std::string* error) override {
    if (error != nullptr)
      *error = "unused";
    return nullptr;
  }
  [[nodiscard]] bool QueuePartial(std::size_t, QueuedPartial*,
                                  std::string* error) override {
    if (error != nullptr)
      *error = "unused";
    return false;
  }
  [[nodiscard]] bool CheckQueued(std::string*) override { return true; }
  [[nodiscard]] bool SupportsBulkTransfer() const noexcept override {
    return true;
  }
  [[nodiscard]] bool TransferBulk(const void* send_data, std::size_t send_bytes,
                                  bool send_is_device, void* recv_data,
                                  std::size_t recv_bytes, bool recv_is_device,
                                  hipStream_t stream,
                                  std::string* error) override {
    (void)send_is_device;
    (void)recv_is_device;
    std::unique_lock lk(pair_->mu);
    const std::size_t my_round = pair_->round;
    pair_->slots[rank_] = {true,      send_data,  send_bytes,
                           recv_data, recv_bytes, stream};
    pair_->cv.notify_all();
    pair_->cv.wait(lk, [&] {
      return pair_->aborted ||
             (pair_->slots[0].ready && pair_->slots[1].ready) ||
             pair_->round != my_round;
    });
    if (pair_->aborted) {
      if (error != nullptr)
        *error = "aborted";
      return false;
    }
    const auto& mine = pair_->slots[rank_];
    const auto& peer = pair_->slots[1U - rank_];
    if (mine.recv_bytes != peer.send_bytes ||
        mine.send_bytes != peer.recv_bytes) {
      pair_->aborted = true;
      pair_->cv.notify_all();
      if (error != nullptr)
        *error = "bulk byte mismatch";
      return false;
    }
    const std::size_t n = mine.recv_bytes;
    const void* src = peer.send_data;
    void* dst = mine.recv_data;
    lk.unlock();
    if (n != 0 && (hipMemcpy(dst, src, n, hipMemcpyDefault) != hipSuccess ||
                   hipDeviceSynchronize() != hipSuccess)) {
      lk.lock();
      pair_->aborted = true;
      pair_->cv.notify_all();
      if (error != nullptr)
        *error = "mock bulk copy failed";
      return false;
    }
    lk.lock();
    if (++pair_->copy_done == 2) {
      pair_->slots[0].ready = false;
      pair_->slots[1].ready = false;
      pair_->copy_done = 0;
      ++pair_->round;
      pair_->cv.notify_all();
    } else {
      pair_->cv.wait(
          lk, [&] { return pair_->aborted || pair_->round != my_round; });
    }
    return !pair_->aborted;
  }

private:
  std::uint32_t rank_;
  std::shared_ptr<MockBulkPair> pair_;
};

void CheckTpCooperativeUpload(const std::filesystem::path& dir) {
  qfn::Config c = SyntheticConfig();
  c.hidden_size = 256;
  c.vocab_size = 64;
  c.context_length = 256;
  c.hc_low_rank = 64;
  c.num_heads = 4;
  c.num_kv_heads = 2;
  c.head_dim = 64;
  c.indexer_heads = 2;
  c.indexer_head_dim = 32;
  c.ssm_head_dim = 64;
  c.ssm_num_k_heads = 4;
  c.ssm_num_v_heads = 8;
  c.ssm_inner_size = 512;
  c.num_experts = 8;
  c.num_experts_used = 4;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 1;
  c.ple_head_dim = 64;
  c.ple_eos_token = 63;

  std::vector<std::uint8_t> trunk_bytes;
  std::vector<std::uint8_t> mtp_bytes;
  std::vector<std::string> tensor_names;
  tensor_names.reserve(256);
  std::uint32_t rng = 0xC00FED1U;
  auto next_byte = [&]() {
    rng = rng * 1664525U + 1013904223U;
    return static_cast<std::uint8_t>((rng >> 24) & 0xFFU);
  };
  auto make_tensor = [&](std::vector<std::uint8_t>& blob, std::uint32_t shard,
                         std::string_view name, gufo::core::GgmlType type,
                         std::uint64_t cols, std::uint64_t rows,
                         std::uint64_t experts = 1) {
    tensor_names.emplace_back(name);
    qfn::TensorRef t;
    t.name = tensor_names.back();
    t.type = type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.shard = shard;
    t.file_offset = blob.size();
    const std::size_t n = t.SizeBytes();
    blob.resize(t.file_offset + n);
    for (std::size_t i = 0; i < n; ++i) {
      if (type == gufo::core::GgmlType::kF32 && (i % 4) == 3) {
        blob[t.file_offset + i] = 0x3D;  // finite small positive floats
      } else {
        blob[t.file_offset + i] = next_byte();
      }
    }
    return t;
  };
  auto make_mixer = [&](std::vector<std::uint8_t>& blob, std::uint32_t shard,
                        const std::string& prefix,
                        gufo::core::GgmlType inject) {
    qfn::HcMixer m;
    const std::uint64_t hc = c.HcDim();
    m.norm = make_tensor(blob, shard, prefix + "_norm",
                         gufo::core::GgmlType::kF32, hc, 1);
    m.down = make_tensor(blob, shard, prefix + "_down",
                         gufo::core::GgmlType::kQ8_0, hc, c.hc_low_rank);
    m.up = make_tensor(blob, shard, prefix + "_up", gufo::core::GgmlType::kQ8_0,
                       c.hc_low_rank, hc);
    if (prefix.find("head") == std::string::npos) {
      m.inject =
          make_tensor(blob, shard, prefix + "_inject", inject, hc, c.hc_count);
    }
    return m;
  };
  auto fill_layer = [&](std::vector<std::uint8_t>& blob, std::uint32_t shard,
                        std::uint32_t il, bool linear, bool ple, bool nextn) {
    qfn::LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const auto inject = (il == 0)   ? gufo::core::GgmlType::kF32
                        : (il == 1) ? gufo::core::GgmlType::kQ8_0
                                    : gufo::core::GgmlType::kBF16;
    l.hc_attn = make_mixer(blob, shard, p + "hc_attn", inject);
    l.hc_ffn = make_mixer(blob, shard, p + "hc_ffn", inject);
    if (linear) {
      l.ssm_qkv =
          make_tensor(blob, shard, p + "ssm_qkv", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.SsmConvChannels());
      l.ssm_gate =
          make_tensor(blob, shard, p + "ssm_gate", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.SsmValueDim());
      l.ssm_conv1d =
          make_tensor(blob, shard, p + "ssm_conv1d", gufo::core::GgmlType::kF32,
                      c.ssm_conv_kernel, c.SsmConvChannels());
      l.ssm_alpha =
          make_tensor(blob, shard, p + "ssm_alpha", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.ssm_num_v_heads);
      l.ssm_beta =
          make_tensor(blob, shard, p + "ssm_beta", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.ssm_num_v_heads);
      l.ssm_dt = make_tensor(blob, shard, p + "ssm_dt",
                             gufo::core::GgmlType::kF32, c.ssm_num_v_heads, 1);
      l.ssm_a = make_tensor(blob, shard, p + "ssm_a",
                            gufo::core::GgmlType::kF32, c.ssm_num_v_heads, 1);
      l.ssm_norm = make_tensor(blob, shard, p + "ssm_norm",
                               gufo::core::GgmlType::kF32, c.ssm_head_dim, 1);
      l.ssm_out =
          make_tensor(blob, shard, p + "ssm_out", gufo::core::GgmlType::kQ8_0,
                      c.SsmValueDim(), c.hidden_size);
    } else {
      l.attn_q =
          make_tensor(blob, shard, p + "attn_q", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, 2 * c.AttentionQDim());
      l.attn_k =
          make_tensor(blob, shard, p + "attn_k", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.AttentionKvDim());
      l.attn_v =
          make_tensor(blob, shard, p + "attn_v", gufo::core::GgmlType::kQ8_0,
                      c.hidden_size, c.AttentionKvDim());
      l.attn_out =
          make_tensor(blob, shard, p + "attn_out", gufo::core::GgmlType::kQ8_0,
                      c.AttentionQDim(), c.hidden_size);
      l.attn_q_norm = make_tensor(blob, shard, p + "attn_q_norm",
                                  gufo::core::GgmlType::kF32, c.head_dim, 1);
      l.attn_k_norm = make_tensor(blob, shard, p + "attn_k_norm",
                                  gufo::core::GgmlType::kF32, c.head_dim, 1);
      l.indexer_q =
          make_tensor(blob, shard, p + "indexer_q", gufo::core::GgmlType::kBF16,
                      c.hidden_size, c.indexer_heads * c.indexer_head_dim);
      l.indexer_k =
          make_tensor(blob, shard, p + "indexer_k", gufo::core::GgmlType::kBF16,
                      c.hidden_size, c.indexer_head_dim);
      l.indexer_q_norm =
          make_tensor(blob, shard, p + "indexer_q_norm",
                      gufo::core::GgmlType::kF32, c.indexer_head_dim, 1);
      l.indexer_k_norm =
          make_tensor(blob, shard, p + "indexer_k_norm",
                      gufo::core::GgmlType::kF32, c.indexer_head_dim, 1);
    }
    if (ple) {
      l.ple_key =
          make_tensor(blob, shard, p + "ple_key", gufo::core::GgmlType::kQ8_0,
                      c.PleEmbeddingDim(), c.HcDim());
      l.ple_value =
          make_tensor(blob, shard, p + "ple_value", gufo::core::GgmlType::kQ8_0,
                      c.PleEmbeddingDim(), c.hidden_size);
      l.ple_norm_key = make_tensor(blob, shard, p + "ple_norm_key",
                                   gufo::core::GgmlType::kF32, c.HcDim(), 1);
      l.ple_norm_query = make_tensor(blob, shard, p + "ple_norm_query",
                                     gufo::core::GgmlType::kF32, c.HcDim(), 1);
      l.ple_norm_conv = make_tensor(blob, shard, p + "ple_norm_conv",
                                    gufo::core::GgmlType::kF32, c.HcDim(), 1);
      l.ple_conv1d =
          make_tensor(blob, shard, p + "ple_conv1d", gufo::core::GgmlType::kF32,
                      c.ple_conv_kernel, c.HcDim());
    }
    l.router =
        make_tensor(blob, shard, p + "router", gufo::core::GgmlType::kF32,
                    c.hidden_size, c.num_experts);
    const auto exp_t =
        (il == 2) ? gufo::core::GgmlType::kQ8_0 : gufo::core::GgmlType::kQ4_K;
    l.ffn_gate_exps = make_tensor(blob, shard, p + "gate_exps", exp_t,
                                  c.hidden_size, c.expert_ff, c.num_experts);
    l.ffn_up_exps = make_tensor(blob, shard, p + "up_exps", exp_t,
                                c.hidden_size, c.expert_ff, c.num_experts);
    l.ffn_down_exps = make_tensor(
        blob, shard, p + "down_exps",
        (il == 2) ? gufo::core::GgmlType::kQ8_0 : gufo::core::GgmlType::kQ5_1,
        c.expert_ff, c.hidden_size, c.num_experts);
    l.shexp_gate_inp =
        make_tensor(blob, shard, p + "shexp_inp", gufo::core::GgmlType::kF32,
                    c.hidden_size, 1);
    l.shexp_gate =
        make_tensor(blob, shard, p + "shexp_gate", gufo::core::GgmlType::kQ8_0,
                    c.hidden_size, c.shared_expert_ff);
    l.shexp_up =
        make_tensor(blob, shard, p + "shexp_up", gufo::core::GgmlType::kQ8_0,
                    c.hidden_size, c.shared_expert_ff);
    l.shexp_down =
        make_tensor(blob, shard, p + "shexp_down", gufo::core::GgmlType::kQ8_0,
                    c.shared_expert_ff, c.hidden_size);
    if (nextn) {
      l.nextn_enorm = make_tensor(blob, shard, p + "nextn_enorm",
                                  gufo::core::GgmlType::kF32, c.hidden_size, 1);
      l.nextn_hnorm = make_tensor(blob, shard, p + "nextn_hnorm",
                                  gufo::core::GgmlType::kF32, c.HcDim(), 1);
      l.nextn_eh_proj =
          make_tensor(blob, shard, p + "nextn_eh", gufo::core::GgmlType::kQ8_0,
                      2 * c.hidden_size, c.hidden_size);
      l.nextn_head =
          make_mixer(blob, shard, p + "nextn_head", gufo::core::GgmlType::kF32);
    }
    return l;
  };

  qfn::ModelWeights w;
  w.config = c;
  w.token_embd =
      make_tensor(trunk_bytes, 0, "token_embd", gufo::core::GgmlType::kQ8_0,
                  c.hidden_size, c.vocab_size);
  w.output = make_tensor(trunk_bytes, 0, "output", gufo::core::GgmlType::kQ8_0,
                         c.hidden_size, c.vocab_size);
  w.hc_head =
      make_mixer(trunk_bytes, 0, "output_hc_head", gufo::core::GgmlType::kF32);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(fill_layer(trunk_bytes, 0, il, c.IsLinearLayer(il),
                                  c.IsPleLayer(il), false));
  }
  qfn::MtpWeights mtp;
  mtp.config = c;
  mtp.block = fill_layer(mtp_bytes, 0, c.num_layers, false, false, true);

  // Bind host `data` pointers (e.g. for BF16 inject widening) after vector
  // growth stabilizes.
  auto bind_ptr = [](std::vector<std::uint8_t>& blob, qfn::TensorRef& t) {
    if (t.cols != 0) {
      t.data = blob.data() + t.file_offset;
    }
  };
  auto bind_layer = [&](std::vector<std::uint8_t>& blob, qfn::LayerWeights& l) {
    for (qfn::TensorRef* t :
         {&l.hc_attn.norm,    &l.hc_attn.down,   &l.hc_attn.up,
          &l.hc_attn.inject,  &l.hc_ffn.norm,    &l.hc_ffn.down,
          &l.hc_ffn.up,       &l.hc_ffn.inject,  &l.ssm_qkv,
          &l.ssm_gate,        &l.ssm_conv1d,     &l.ssm_alpha,
          &l.ssm_beta,        &l.ssm_dt,         &l.ssm_a,
          &l.ssm_norm,        &l.ssm_out,        &l.attn_q,
          &l.attn_k,          &l.attn_v,         &l.attn_out,
          &l.attn_q_norm,     &l.attn_k_norm,    &l.indexer_q,
          &l.indexer_k,       &l.indexer_q_norm, &l.indexer_k_norm,
          &l.ple_key,         &l.ple_value,      &l.ple_norm_key,
          &l.ple_norm_query,  &l.ple_norm_conv,  &l.ple_conv1d,
          &l.router,          &l.ffn_gate_exps,  &l.ffn_up_exps,
          &l.ffn_down_exps,   &l.shexp_gate_inp, &l.shexp_gate,
          &l.shexp_up,        &l.shexp_down,     &l.nextn_enorm,
          &l.nextn_hnorm,     &l.nextn_eh_proj,  &l.nextn_head.norm,
          &l.nextn_head.down, &l.nextn_head.up}) {
      bind_ptr(blob, *t);
    }
  };
  bind_ptr(trunk_bytes, w.token_embd);
  bind_ptr(trunk_bytes, w.output);
  bind_ptr(trunk_bytes, w.hc_head.norm);
  bind_ptr(trunk_bytes, w.hc_head.down);
  bind_ptr(trunk_bytes, w.hc_head.up);
  for (auto& l : w.layers) {
    bind_layer(trunk_bytes, l);
  }
  bind_layer(mtp_bytes, mtp.block);

  const auto trunk_path = dir / "tp_trunk.bin";
  const auto mtp_path = dir / "tp_mtp.bin";
  for (const auto& [p, blob] : std::array{std::pair{&trunk_path, &trunk_bytes},
                                          std::pair{&mtp_path, &mtp_bytes}}) {
    std::ofstream out(*p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(blob->data()),
              static_cast<std::streamsize>(blob->size()));
    if (!out) {
      throw std::runtime_error("TP upload fixture write failed");
    }
  }
  const auto trunk_fd = gufo::platform::OpenReadFile(trunk_path);
  const auto mtp_fd = gufo::platform::OpenReadFile(mtp_path);
  struct DualFdGuard {
    gufo::platform::PlatformFile a, b;
    ~DualFdGuard() {
      gufo::platform::CloseFile(a);
      gufo::platform::CloseFile(b);
    }
  } fds{trunk_fd, mtp_fd};
  const std::vector<gufo::core::GgufMappedRegion> shards{
      {trunk_bytes.data(), trunk_bytes.size(), trunk_fd},
      {mtp_bytes.data(), mtp_bytes.size(), mtp_fd},
  };

  std::string err0, err1;
  const auto p0 =
      qfn::distributed::TpPartition::Create(c.expert_ff, 0, 2, &err0);
  const auto p1 =
      qfn::distributed::TpPartition::Create(c.expert_ff, 1, 2, &err1);
  if (!p0 || !p1) {
    throw std::runtime_error("TpPartition::Create failed");
  }
  auto local0 = rocm::DeviceModelTestAccess::UploadShardsForTest(
      w, &mtp, shards, 1, &err0, &*p0, nullptr);
  auto local1 = rocm::DeviceModelTestAccess::UploadShardsForTest(
      w, &mtp, shards, 1, &err1, &*p1, nullptr);
  if (!local0 || !local1) {
    Throw("local TP UploadShards", local0 ? err1 : err0);
  }

  auto pair = std::make_shared<MockBulkPair>();
  MockBulkCommunicator comm0(0, pair), comm1(1, pair);
  std::unique_ptr<rocm::DeviceModel> coop0, coop1;
  std::thread t0([&] {
    coop0 = rocm::DeviceModelTestAccess::UploadShardsForTest(
        w, &mtp, shards, 1, &err0, &*p0, &comm0);
  });
  std::thread t1([&] {
    coop1 = rocm::DeviceModelTestAccess::UploadShardsForTest(
        w, &mtp, shards, 1, &err1, &*p1, &comm1);
  });
  t0.join();
  t1.join();
  if (!coop0 || !coop1) {
    Throw("cooperative TP UploadShards", coop0 ? err1 : err0);
  }
  rocm::DeviceModelTestAccess::VerifyEqual(*local0, *coop0);
  rocm::DeviceModelTestAccess::VerifyEqual(*local1, *coop1);
  std::cout << "TP cooperative RDMA weight upload matches local bit-for-bit ("
            << coop0->tp_load_info() << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  const bool graph_only =
      argc == 2 && std::string_view(argv[1]) == "--decode-graph-only";
  if (argc != 1 && !graph_only)
    return 2;
  try {
    auto config = SyntheticConfig();
    if (graph_only) {
      config.vocab_size = 256;
      config.ple_eos_token = 255;
      config.indexer_top_k = 64;
    }
    auto model = rocm::DeviceModelTestAccess::Build(config);
    std::string error;
    if (!graph_only && !model->SetDraftVocab(2048, {8000, 8001}, &error))
      Throw("draft vocabulary", error);
    // The n-gram rows come from a BF16 table file, as from the artifact.
    TemporaryDirectory temp("qfn-wide-verification");
    const auto path = temp.path() / "ngram.bin";
    {
      rocm::DeviceModelTestAccess rng{*model, 0xB16};
      std::vector<std::uint16_t> rows(config.ple_rows * config.ple_head_dim);
      for (auto& v : rows) {
        const float f = 0.1F * rng.Uniform();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        v = static_cast<std::uint16_t>(bits >> 16);
      }
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(rows.data()),
                static_cast<std::streamsize>(rows.size() * 2));
      if (!out)
        throw std::runtime_error("n-gram table write");
    }
    const auto file = gufo::platform::OpenReadFile(path);
    auto ngram =
        qfn::NgramTable::Open(file, 0, config.ple_rows, config.ple_head_dim,
                              gufo::core::GgmlType::kBF16, &error);
    gufo::platform::CloseFile(file);
    if (!ngram)
      Throw("n-gram table", error);
    // A whole 2,030-token prompt in one pass needs the wide scratch. The
    // focused graph regression needs only short prompts around a small budget.
    auto exec = Executor::Create(*model, ngram.get(),
                                 {.max_batch = graph_only ? 128U : 2048U,
                                  .max_logit_rows = 8,
                                  .max_speculative = 8},
                                 &error);
    if (!exec)
      Throw("executor", error);
    if (graph_only) {
      DecodeGraphChecks(*exec);
      return 0;
    }
    if (WideChecks(*exec) != 0)
      return 1;
    CheckWeightUploadCopyColumns(temp.path());
    CheckTpCooperativeUpload(temp.path());
    std::cout << "wide verification matches eight-row passes\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
