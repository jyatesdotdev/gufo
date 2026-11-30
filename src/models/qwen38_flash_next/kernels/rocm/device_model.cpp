#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/weight_source.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

namespace flash_next = ext::qwen::flash_next;

namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Expands Q8_0 weights to F32 instead of narrowing F32 to F16.
  bool expand_q8{false};
  std::size_t source_bytes{0};
};

/// Whether every trunk layer's GDN or attention heads split evenly across
/// `world` ranks with whole query groups, and every piece is whole rows or
/// whole quantization blocks of Q8_0 projections.
bool SplitMixersFit(const ModelWeights& w, std::uint32_t world,
                    std::string* why) {
  const Config& c = w.config;
  if (c.ssm_num_k_heads == 0 || c.ssm_num_k_heads % world != 0 ||
      c.ssm_num_v_heads % c.ssm_num_k_heads != 0 || c.num_kv_heads == 0 ||
      c.num_kv_heads % world != 0 || c.num_heads % c.num_kv_heads != 0 ||
      c.ssm_head_dim % 32 != 0 || c.head_dim % 32 != 0) {
    *why = "head counts";
    return false;
  }
  const auto q8 = [](const TensorRef& t) {
    return !t.empty() && t.type == core::GgmlType::kQ8_0;
  };
  for (const auto& l : w.layers) {
    const bool fits =
        l.linear ? q8(l.ssm_qkv) && q8(l.ssm_gate) && q8(l.ssm_out) &&
                       l.ssm_qkv.cols == l.ssm_gate.cols &&
                       (l.ssm_alpha.type == core::GgmlType::kF32 ||
                        l.ssm_alpha.type == core::GgmlType::kQ8_0) &&
                       l.ssm_beta.type == l.ssm_alpha.type &&
                       l.ssm_beta.cols == l.ssm_alpha.cols &&
                       l.ssm_conv1d.type == core::GgmlType::kF32 &&
                       l.ssm_dt.type == core::GgmlType::kF32 &&
                       l.ssm_a.type == core::GgmlType::kF32
                 : q8(l.attn_q) && q8(l.attn_k) && q8(l.attn_v) &&
                       q8(l.attn_out) && l.attn_q.cols == l.attn_k.cols &&
                       l.attn_q.cols == l.attn_v.cols;
    if (!fits) {
      *why = "projection types of a trunk layer";
      return false;
    }
  }
  return true;
}

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  const distributed::TpPartition* partition{nullptr};
  const Config* config{nullptr};
  std::uint64_t requested{0};
  /// Uploads the tensors with format_state; null for a GGUF upload.
  flash_next::WeightSource* source{nullptr};
  /// Bytes the measuring walk requested: the whole upload.
  std::uint64_t measured{0};

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  /// What a weight source's Upload sees of this walk.
  struct Context final : flash_next::UploadContext {
    Uploader& up;
    explicit Context(Uploader& uploader) : up(uploader) {}
    [[nodiscard]] bool Measuring() const noexcept override {
      return up.Measuring();
    }
    [[nodiscard]] bool Allocate(void** pointer, std::size_t size) override {
      *pointer = nullptr;
      if (up.Allocate(pointer, size) != hipSuccess)
        return false;
      if (!up.Measuring()) {
        up.allocations.push_back(*pointer);
        up.bytes += size;
      }
      return true;
    }
    // The measuring walk copies nothing.
    [[nodiscard]] bool CopyFromRegion(std::uint32_t region,
                                      std::uint64_t offset, std::size_t size,
                                      void* device) override {
      return up.Measuring() || up.stager.Copy(up.shard_base + region, offset,
                                              size, device, up.error);
    }
    [[nodiscard]] bool Finish() override {
      return up.Measuring() || up.stager.Finish(up.error);
    }
    void Fail(std::string_view message) override {
      up.Fail(std::string(message));
    }
  };

  /// Queues one payload copy from a mapped region, or from host memory the
  /// weight source prepared (kHostShard).
  [[nodiscard]] bool Source(const TensorRef& t, std::size_t size,
                            void* device,
                            std::uint64_t relative_offset = 0) {
    if (t.shard == kHostShard) {
      if (hipMemcpy(device,
                    static_cast<const std::uint8_t*>(t.data) + relative_offset,
                    size, hipMemcpyHostToDevice) == hipSuccess)
        return true;
      if (error != nullptr)
        *error = "host tensor copy failed";
      return false;
    }
    return stager.Copy(shard_base + t.shard, t.file_offset + relative_offset,
                       size, device, error);
  }

  DeviceTensor CopyFormat(const TensorRef& t,
                          const flash_next::UploadHint& hint) {
    if (source == nullptr) {
      Fail("no weight source uploads " + std::string(t.name));
      return {};
    }
    Context context(*this);
    const flash_next::Tensor d = source->Upload(t, hint, context);
    if (!ok || Measuring())
      return {};
    if (d.empty() || d.format_state() == nullptr) {
      Fail("weight source upload failed for " + std::string(t.name));
      return {};
    }
    // No GGUF route reads an encoded tensor: every type-gated kernel choice
    // (Q8_0 GEMVs, WMMA experts, tiled projections) declines kI32.
    DeviceTensor device = FromTensor(d);
    device.type = core::GgmlType::kI32;
    return device;
  }

  /// A tensor with format_state outside the projections the stages run:
  /// its bytes would reach a raw GGUF kernel.
  bool RejectFormat(const TensorRef& t) {
    if (t.format_state == nullptr)
      return false;
    Fail("encoded tensor " + std::string(t.name) +
         " is only supported on a stage-run projection");
    return true;
  }

  /// A failed allocation of `size` bytes for `name`. The placement and the
  /// share already allocated tell a full device heap (hipMalloc) from
  /// system-wide GPU memory that other processes hold (managed).
  void FailAllocation(std::string_view name, std::size_t size) {
    std::ostringstream message;
    message << "device allocation failed for " << name << " (" << size
            << " bytes";
    if (weights != nullptr) {
      constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
      message << std::fixed << std::setprecision(1) << "; "
              << static_cast<double>(requested - size) / kGib << " of "
              << static_cast<double>(measured) / kGib
              << " GiB of weights allocated, as "
              << (weights->placement() == hip::Placement::kMalloc
                      ? "device memory"
                      : "managed memory");
    }
    message << ')';
    Fail(message.str());
  }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  /// A projection the executor runs through Dense / Experts, which hand
  /// encoded tensors to the stages (Linear, LinearGroup).
  DeviceTensor Projection(const TensorRef& t,
                          const flash_next::UploadHint& hint = {}) {
    if (t.empty() || !ok)
      return {};
    if (t.format_state != nullptr)
      return CopyFormat(t, hint);
    return Copy(t);
  }

  DeviceTensor CopyRange(const TensorRef& t, std::uint64_t relative_offset,
                         std::size_t size, std::uint32_t experts) {
    DeviceTensor d;
    if (t.empty() || !ok || RejectFormat(t)) {
      return d;
    }
    const std::size_t tensor_bytes = t.SizeBytes();
    if (size > tensor_bytes || relative_offset > tensor_bytes - size ||
        size > std::numeric_limits<std::size_t>::max() - kTailMargin ||
        t.cols > std::numeric_limits<std::uint32_t>::max() ||
        t.rows > std::numeric_limits<std::uint32_t>::max()) {
      Fail("weight range geometry is invalid for " + std::string(t.name));
      return d;
    }
    if (relative_offset >
        std::numeric_limits<std::uint64_t>::max() - t.file_offset) {
      Fail("weight range offset overflow for " + std::string(t.name));
      return d;
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!Source(t, size, ptr, relative_offset)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = experts;
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  DeviceTensor Copy(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    return CopyRange(t, 0, t.SizeBytes(),
                     static_cast<std::uint32_t>(t.experts));
  }

  /// A gate or up projection: this rank's rows of every expert. Each share is
  /// a contiguous range of the file, so only it is read.
  DeviceTensor CopyExpertRows(const TensorRef& t) {
    if (t.empty() || !ok || partition == nullptr) {
      return Projection(t);
    }
    if (RejectFormat(t)) {
      return {};
    }
    const std::size_t row_bytes = t.RowBytes();
    if (t.rows != partition->expert_ff || row_bytes == 0 ||
        t.experts > std::numeric_limits<std::uint32_t>::max() ||
        t.cols > std::numeric_limits<std::uint32_t>::max()) {
      Fail("routed tensor does not match the TP split: " + std::string(t.name));
      return {};
    }
    const std::size_t share = partition->ff_count * row_bytes;
    const std::size_t size = share * t.experts;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return {};
    }
    if (Measuring())
      return {};
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    for (std::uint64_t e = 0; e < t.experts; ++e) {
      const std::uint64_t first_row = e * t.rows + partition->ff_begin;
      if (!Source(t, share, static_cast<std::uint8_t*>(ptr) + e * share,
                  first_row * row_bytes)) {
        Fail("upload failed for " + std::string(t.name) +
             (error != nullptr ? ": " + *error : std::string()));
        return {};
      }
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    DeviceTensor d;
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = partition->ff_count;
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// A down projection: this rank's columns of every expert's rows.
  DeviceTensor CopyExpertColumns(const TensorRef& t) {
    if (t.empty() || !ok || partition == nullptr) {
      return Copy(t);
    }
    if (t.cols != partition->expert_ff) {
      Fail("routed tensor does not match the TP split: " + std::string(t.name));
      return {};
    }
    if (SpanBytes(t.type, partition->ff_count) == 0) {
      Fail("routed tensor share is not whole quantization blocks: " +
           std::string(t.name) + ": " + std::to_string(partition->ff_count) +
           " columns must be a multiple "
           "of the quantization block size (32 for Q8_0 and Q5_1, 256 for "
           "Q4_K and Q5_K)");
      return {};
    }
    return CopyColumns(t, partition->ff_begin, partition->ff_count);
  }

  /// Bytes of `elements` consecutive values of one row, or zero when the
  /// count is not a whole number of quantization blocks.
  static std::size_t SpanBytes(core::GgmlType type, std::size_t elements) {
    switch (type) {
      case core::GgmlType::kF32:
        return elements * 4;
      case core::GgmlType::kF16:
      case core::GgmlType::kBF16:
        return elements * 2;
      default:
        return gufo::quant::QuantizedRowBytes(type, elements);
    }
  }

  /// Rows [begin, begin + count) of a matrix.
  DeviceTensor CopyRows(const TensorRef& t, std::uint32_t begin,
                        std::uint32_t count) {
    const std::size_t row_bytes = t.RowBytes();
    DeviceTensor d = CopyRange(t, static_cast<std::uint64_t>(begin) * row_bytes,
                               static_cast<std::size_t>(count) * row_bytes, 1);
    d.rows = count;
    return d;
  }

  /// Columns [begin, begin + count) of every row (of every stacked expert),
  /// split on a quantization-block boundary without dequantizing or changing
  /// any weight.
  DeviceTensor CopyColumns(const TensorRef& t, std::uint32_t begin,
                           std::uint32_t count) {
    return GatherColumns(t, {{begin, count}});
  }

  /// The listed column ranges of every row, side by side in order, each on a
  /// quantization-block boundary.
  DeviceTensor GatherColumns(
      const TensorRef& t,
      const std::vector<std::pair<std::uint32_t, std::uint32_t>>& ranges) {
    const std::size_t row_bytes = t.RowBytes();
    std::size_t part_row = 0;
    std::uint32_t cols = 0;
    for (const auto& [begin, count] : ranges) {
      const std::size_t span = SpanBytes(t.type, count);
      if ((begin != 0 && SpanBytes(t.type, begin) == 0) || span == 0 ||
          begin + count > t.cols) {
        Fail("column ranges are not whole quantization blocks: " +
             std::string(t.name));
        return {};
      }
      part_row += span;
      cols += count;
    }
    DeviceTensor full = Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("column split upload failed for " + std::string(t.name));
      return {};
    }
    DeviceTensor d = full;
    d.cols = cols;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t part_bytes = part_row * rows;
    if (Allocate(&d.data, part_bytes + kTailMargin) != hipSuccess) {
      Fail("column split allocation failed for " + std::string(t.name));
      return {};
    }
    if (Measuring())
      return d;
    allocations.push_back(d.data);
    bytes += part_bytes + kTailMargin;
    std::size_t at = 0;
    for (const auto& [begin, count] : ranges) {
      const std::size_t span = SpanBytes(t.type, count);
      if (hipMemcpy2D(static_cast<std::uint8_t*>(d.data) + at, part_row,
                      static_cast<const std::uint8_t*>(full.data) +
                          (begin == 0 ? 0 : SpanBytes(t.type, begin)),
                      row_bytes, span, rows,
                      hipMemcpyDeviceToDevice) != hipSuccess) {
        Fail("column split copy failed for " + std::string(t.name));
        return {};
      }
      at += span;
    }
    if (hipMemset(static_cast<std::uint8_t*>(d.data) + part_bytes, 0,
                  kTailMargin) != hipSuccess) {
      Fail("column split copy failed for " + std::string(t.name));
      return {};
    }
    std::erase(allocations, full.data);
    (void)hipFree(full.data);
    bytes -= t.SizeBytes() + kTailMargin;
    return d;
  }

  /// A contiguous range of a matrix's rows, or of a vector's elements.
  struct Span {
    const TensorRef* t;
    std::uint64_t begin;
    std::uint64_t count;
  };

  /// Rows of matrices of one type and width, in the listed order, read
  /// straight from the files. With `narrow`, F32 or Q8_0 rows become F16
  /// as in Stack: Q8_0 rows are expanded to F32 first.
  DeviceTensor GatherRows(const std::vector<Span>& spans, bool narrow) {
    DeviceTensor d;
    if (!ok || spans.empty()) {
      return d;
    }
    const TensorRef& first = *spans.front().t;
    const std::size_t row_bytes = first.RowBytes();
    std::uint64_t rows = 0;
    for (const Span& span : spans) {
      if (RejectFormat(*span.t))
        return d;
      if (span.t->empty() || span.t->type != first.type ||
          span.t->cols != first.cols || span.t->experts != 1 ||
          span.begin + span.count > span.t->rows ||
          (narrow && first.type != core::GgmlType::kF32 &&
           first.type != core::GgmlType::kQ8_0)) {
        Fail("row gather needs rows of one type and width: " +
             std::string(span.t->name));
        return d;
      }
      rows += span.count;
    }
    const std::size_t size = rows * row_bytes;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for gathered tensor");
      return d;
    }
    if (Measuring()) {
      if (narrow) {
        const std::size_t count = rows * first.cols;
        if (first.type == core::GgmlType::kQ8_0)
          (void)Allocate(&ptr, count * sizeof(float) + kTailMargin);
        (void)Allocate(&ptr, count * sizeof(std::uint16_t) + kTailMargin);
      }
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    std::size_t offset = 0;
    for (const Span& span : spans) {
      if (!Source(*span.t, span.count * row_bytes,
                  static_cast<std::uint8_t*>(ptr) + offset,
                  span.begin * row_bytes)) {
        Fail("upload failed for " + std::string(span.t->name));
        return d;
      }
      offset += span.count * row_bytes;
    }
    d.type = first.type;
    d.cols = static_cast<std::uint32_t>(first.cols);
    d.rows = static_cast<std::uint32_t>(rows);
    if (!narrow) {
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      if (d.type == core::GgmlType::kQ8_0) {
        max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      }
      return d;
    }
    const std::size_t count = rows * first.cols;
    void* f32 = ptr;
    if (first.type == core::GgmlType::kQ8_0) {
      if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
        Fail("hipMalloc failed for expanded gathered tensor");
        return d;
      }
      allocations.push_back(f32);
      bytes += count * sizeof(float) + kTailMargin;
      conversions.push_back({ptr, f32, count, true, size});
    }
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("hipMalloc failed for gathered tensor");
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    conversions.push_back({f32, half, count, false, count * sizeof(float)});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  /// Elements of an F32 vector in the listed order.
  DeviceTensor GatherElements(const std::vector<Span>& spans) {
    DeviceTensor d;
    if (!ok || spans.empty()) {
      return d;
    }
    std::uint64_t count = 0;
    for (const Span& span : spans) {
      if (RejectFormat(*span.t))
        return d;
      if (span.t->empty() || span.t->type != core::GgmlType::kF32 ||
          span.t->rows != 1 || span.begin + span.count > span.t->cols) {
        Fail("element gather needs an F32 vector: " +
             std::string(span.t->name));
        return d;
      }
      count += span.count;
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for gathered vector");
      return d;
    }
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    bytes += count * sizeof(float) + kTailMargin;
    std::size_t offset = 0;
    for (const Span& span : spans) {
      if (!Source(*span.t, span.count * sizeof(float),
                  static_cast<std::uint8_t*>(ptr) + offset,
                  span.begin * sizeof(float))) {
        Fail("upload failed for " + std::string(span.t->name));
        return d;
      }
      offset += span.count * sizeof(float);
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + offset, 0,
                         kTailMargin, nullptr);
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(count);
    d.rows = 1;
    return d;
  }

  /// This rank's heads of a GDN layer. Value head h reads key head h % k, so
  /// a rank's k/world key heads serve the value heads in v/k groups of k/world.
  void SplitLinear(const LayerWeights& l, DeviceLayer& d) {
    const Config& c = *config;
    const std::uint64_t k = c.ssm_num_k_heads;
    const std::uint64_t dim = c.ssm_head_dim;
    const std::uint64_t k_local = k / partition->world_size;
    const std::uint64_t first = k_local * partition->rank;
    const std::uint64_t groups = c.ssm_num_v_heads / k;
    std::vector<Span> qkv{{&l.ssm_qkv, first * dim, k_local * dim},
                          {&l.ssm_qkv, (k + first) * dim, k_local * dim}};
    std::vector<Span> z, alpha, beta;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out_columns;
    for (std::uint64_t g = 0; g < groups; ++g) {
      const std::uint64_t head = g * k + first;
      qkv.push_back({&l.ssm_qkv, (2 * k + head) * dim, k_local * dim});
      z.push_back({&l.ssm_gate, head * dim, k_local * dim});
      alpha.push_back({&l.ssm_alpha, head, k_local});
      beta.push_back({&l.ssm_beta, head, k_local});
      out_columns.emplace_back(static_cast<std::uint32_t>(head * dim),
                               static_cast<std::uint32_t>(k_local * dim));
    }
    // The convolution runs per channel over the q|k|v projection rows.
    std::vector<Span> conv;
    for (const Span& span : qkv) {
      conv.push_back({&l.ssm_conv1d, span.begin, span.count});
    }
    std::vector<Span> in = qkv;
    in.insert(in.end(), z.begin(), z.end());
    d.ssm_in = GatherRows(in, false);
    std::vector<Span> alpha_beta = alpha;
    alpha_beta.insert(alpha_beta.end(), beta.begin(), beta.end());
    // Match Stack: expand Q8_0 rows before narrowing them to F16.
    d.ssm_alpha_beta = GatherRows(alpha_beta, true);
    d.ssm_conv1d = GatherRows(conv, false);
    std::vector<Span> dt, a;
    for (const Span& span : alpha) {
      dt.push_back({&l.ssm_dt, span.begin, span.count});
      a.push_back({&l.ssm_a, span.begin, span.count});
    }
    d.ssm_dt = GatherElements(dt);
    d.ssm_a = GatherElements(a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = GatherColumns(l.ssm_out, out_columns);
  }

  /// This rank's heads of an attention layer: query head h reads KV head
  /// h / (heads / kv_heads), so each rank keeps whole query groups.
  void SplitAttention(const LayerWeights& l, DeviceLayer& d) {
    const Config& c = *config;
    const std::uint64_t dim = c.head_dim;
    const std::uint64_t kv_local = c.num_kv_heads / partition->world_size;
    const std::uint64_t q_local = kv_local * (c.num_heads / c.num_kv_heads);
    const std::uint64_t kv_first = kv_local * partition->rank;
    const std::uint64_t q_first = q_local * partition->rank;
    // Query rows interleave each head's query and output gate.
    d.attn_qkv = GatherRows({{&l.attn_q, q_first * 2 * dim, q_local * 2 * dim},
                             {&l.attn_k, kv_first * dim, kv_local * dim},
                             {&l.attn_v, kv_first * dim, kv_local * dim}},
                            false);
    d.attn_out =
        CopyColumns(l.attn_out, static_cast<std::uint32_t>(q_first * dim),
                    static_cast<std::uint32_t>(q_local * dim));
  }

  /// Splits the shared expert's intermediate dimension across ranks when
  /// every piece falls on a block boundary; returns false to keep it whole.
  bool SplitSharedExpert(const LayerWeights& l, DeviceLayer& d) {
    if (partition == nullptr || !partition->distributed() ||
        l.shexp_gate.empty() || l.shexp_up.empty() || l.shexp_down.empty()) {
      return false;
    }
    const std::uint64_t ff = l.shexp_gate.rows;
    const std::uint32_t world = partition->world_size;
    if (ff == 0 || ff % world != 0 || l.shexp_up.rows != ff ||
        l.shexp_down.cols != ff) {
      return false;
    }
    // A share of whole blocks puts every rank's first column on a block
    // boundary too.
    const auto share = static_cast<std::uint32_t>(ff / world);
    const auto begin = share * partition->rank;
    if (SpanBytes(l.shexp_down.type, share) == 0) {
      return false;
    }
    d.shexp_gate = CopyRows(l.shexp_gate, begin, share);
    d.shexp_up = CopyRows(l.shexp_up, begin, share);
    d.shexp_down = CopyColumns(l.shexp_down, begin, share);
    d.shexp_split = true;
    return true;
  }

  /// Uploads a narrow projection the quantized tier does not cover (the
  /// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
  /// expanded once the disk pipeline drains, so it runs the F32 kernels with
  /// its dequantized values instead of quantizing their activations. A BF16
  /// tensor is widened exactly on the host (see HcInjectUploadFor).
  DeviceTensor CopyF32(const TensorRef& t) {
    if (t.empty() || !ok || RejectFormat(t)) {
      return {};
    }
    switch (HcInjectUploadFor(t.type)) {
      case HcInjectUpload::kCopy:
        return Copy(t);
      case HcInjectUpload::kWidenBF16:
        return UploadWidened(t);
      case HcInjectUpload::kExpandQ8_0:
        break;
    }
    DeviceTensor d = Copy(t);
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (!ok) {
      return {};
    }
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, count * sizeof(float) + kTailMargin);
      return {};
    }
    if (Measuring()) {
      return {};
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    conversions.push_back({d.data, f32, count, true, t.SizeBytes()});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(f32) + count * 4, 0,
                         kTailMargin, nullptr);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    return d;
  }

  DeviceTensor UploadWidened(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, count * sizeof(float) + kTailMargin);
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                  kTailMargin) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok || RejectFormat(t))
      return;
    const auto combined = Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes = t.SizeBytes() / t.rows / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= t.SizeBytes() + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV, unless `expand_q8` asks for the F32 stack's F16
  /// route over its dequantized values.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    for (const TensorRef* t : parts) {
      if (RejectFormat(*t))
        return d;
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0)) {
        Fail("stacked upload needs F32 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (!Source(*t, t->SizeBytes(),
                    static_cast<std::uint8_t*>(ptr) + offset)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    if (type == core::GgmlType::kQ8_0 && !expand_q8) {
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * (*parts.begin())->cols;
      f32_bytes = elements * sizeof(float);
      if (Allocate(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      if (!Measuring()) {
        allocations.push_back(f32);
        bytes += f32_bytes + kTailMargin;
        conversions.push_back({ptr, f32, elements, true, size});
      }
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    return {Copy(m.norm), Copy(m.down), Copy(m.up), CopyF32(m.inject)};
  }

  /// `heads` are the layer's heads on this rank; fewer than all split its
  /// GDN or attention block.
  DeviceLayer Layer(const LayerWeights& l, const MixerHeads& heads,
                    bool split) {
    DeviceLayer d;
    d.linear = l.linear;
    d.heads = heads;
    d.mixer_split = split;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->format_state != nullptr ||
            t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (split && l.linear) {
      SplitLinear(l, d);
    } else if (split) {
      SplitAttention(l, d);
    } else {
      if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
        d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
      } else {
        d.ssm_qkv = Projection(l.ssm_qkv);
        d.ssm_gate = Projection(l.ssm_gate);
      }
      d.ssm_conv1d = Copy(l.ssm_conv1d);
      if (l.linear) {
        d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta}, true);
      }
      d.ssm_dt = Copy(l.ssm_dt);
      d.ssm_a = Copy(l.ssm_a);
      d.ssm_norm = Copy(l.ssm_norm);
      d.ssm_out = Projection(l.ssm_out);
      if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
        d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
      } else {
        d.attn_q = Projection(l.attn_q);
        d.attn_k = Projection(l.attn_k);
        d.attn_v = Projection(l.attn_v);
      }
      d.attn_out = Projection(l.attn_out);
    }
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Projection(l.indexer_q);
    d.indexer_k = Projection(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = Copy(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    constexpr flash_next::UploadHint kShared{.beside_routed_experts = true};
    if (partition != nullptr && partition->distributed()) {
      d.ffn_gate_exps = CopyExpertRows(l.ffn_gate_exps);
      d.ffn_up_exps = CopyExpertRows(l.ffn_up_exps);
      d.ffn_down_exps = CopyExpertColumns(l.ffn_down_exps);
      if (!SplitSharedExpert(l, d)) {
        d.shexp_gate = Projection(l.shexp_gate, kShared);
        d.shexp_up = Projection(l.shexp_up, kShared);
        d.shexp_down = Projection(l.shexp_down, kShared);
      }
    } else {
      d.ffn_gate_exps = Projection(l.ffn_gate_exps);
      d.ffn_up_exps = Projection(l.ffn_up_exps);
      d.ffn_down_exps = Projection(l.ffn_down_exps);
      d.shexp_gate = Projection(l.shexp_gate, kShared);
      d.shexp_up = Projection(l.shexp_up, kShared);
      d.shexp_down = Projection(l.shexp_down, kShared);
    }
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    if (!l.nextn_fc_embedding.empty()) {
      d.nextn_fc_embedding = Projection(l.nextn_fc_embedding);
      d.nextn_fc_hidden = Projection(l.nextn_fc_hidden);
    }
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards, const MixerHeads& heads,
                 bool split) {
    Uploaded u;
    u.token_embd = Copy(w.token_embd);
    u.output =
        w.output.format_state == nullptr && w.output.data == w.token_embd.data
            ? u.token_embd
            : Projection(w.output);
    u.hc_head = Mixer(w.hc_head);
    u.layers.reserve(w.layers.size());
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l, heads, split));
      if (!ok) {
        return u;
      }
    }
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      u.mtp = Layer(mtp->block, MixerHeads::All(w.config), false);
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  const DeviceTensor& head = draft_source();
  if (head.empty() || head.rows == 0 || head.format_state != nullptr ||
      (draft_source_.empty() && output_bytes_ % head.rows != 0))
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= head.rows)
    return fail("draft vocabulary prefix must leave rows out");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= head.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  draft_output_ = head;
  draft_output_.rows = prefix_rows;
  if (head.type == core::GgmlType::kQ8_0 && head.cols % 256 == 0) {
    // Drafts read a Q4_K copy of the Q8_0 prefix: the head is the larger
    // part of each draft step's weight traffic, and its proposals are
    // verified, so this changes acceptance only. Each row of the copy is
    // the same at any batch width.
    const std::size_t bytes =
        std::size_t{prefix_rows} * (head.cols / 256) * 144;
    void* q4k = nullptr;
    if (hipMalloc(&q4k, bytes + kTailMargin) != hipSuccess)
      return fail("device allocation failed for the Q4_K draft head");
    allocations_.push_back(q4k);
    bytes_ += bytes + kTailMargin;
    QuantizeQ8_0ToQ4K(head.data, q4k, prefix_rows, head.cols, nullptr);
    if (hipMemsetAsync(static_cast<std::uint8_t*>(q4k) + bytes, 0, kTailMargin,
                       nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
      return fail("Q4_K draft head quantization failed");
    draft_output_.data = q4k;
    draft_output_.type = core::GgmlType::kQ4_K;
    // Greedy drafts find their argmax candidates in a two-bit sketch of
    // these rows and rescore only those (Executor::DraftLogits).
    if (head.cols <= 3072) {
      const std::size_t groups = std::size_t{prefix_rows} * (head.cols / 32);
      void* sketch = nullptr;
      const std::size_t sketch_bytes =
          groups * (sizeof(DraftSketchGroup) + 1) +
          std::size_t{prefix_rows} * sizeof(float) + 2 * sizeof(std::uint32_t);
      if (hipMalloc(&sketch, sketch_bytes) != hipSuccess)
        return fail("device allocation failed for the draft head sketch");
      allocations_.push_back(sketch);
      bytes_ += sketch_bytes;
      auto* codes = static_cast<std::uint8_t*>(sketch);
      auto* row_scales =
          reinterpret_cast<float*>(codes + groups * sizeof(DraftSketchGroup));
      auto* counters =
          reinterpret_cast<std::uint32_t*>(row_scales + prefix_rows);
      auto* scales = reinterpret_cast<std::uint8_t*>(counters + 2);
      SketchQ4K(q4k, codes, scales, row_scales, prefix_rows, head.cols,
                nullptr);
      if (hipMemsetAsync(counters, 0, 2 * sizeof(std::uint32_t), nullptr) !=
              hipSuccess ||
          hipStreamSynchronize(nullptr) != hipSuccess)
        return fail("draft head sketch failed");
      draft_sketch_ = {codes, scales, row_scales, counters};
    }
  }
  draft_specials_ = std::move(specials);
  return true;
}

bool DeviceModel::UseDraftSource(const DeviceTensor& head,
                                 std::string* error_msg) {
  TensorRef ref;
  ref.type = head.type;
  ref.cols = head.cols;
  const std::size_t row_bytes = ref.RowBytes();
  if (head.empty() || head.format_state != nullptr || row_bytes == 0 ||
      head.rows != output_.rows || head.cols != output_.cols ||
      head.experts != 1) {
    if (error_msg != nullptr)
      *error_msg = "draft source must be a GGUF matrix of the head's shape";
    return false;
  }
  draft_source_ = head;
  draft_source_bytes_ = row_bytes * head.rows;
  return true;
}

void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const MtpWeights* mtp,
    flash_next::WeightSource& source, std::string* error_msg,
    const distributed::TpPartition* partition) {
  const auto trunk = source.Regions(false);
  std::vector<core::GgufMappedRegion> shards(trunk.begin(), trunk.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    const auto extra = source.Regions(true);
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, &source,
                      error_msg, partition);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg, const distributed::TpPartition* partition) {
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, nullptr,
                      error_msg, partition);
}

std::unique_ptr<DeviceModel> DeviceModel::UploadShards(
    const ModelWeights& w, const MtpWeights* mtp,
    std::vector<core::GgufMappedRegion> shards, std::uint32_t shard_count,
    flash_next::WeightSource* source, std::string* error_msg,
    const distributed::TpPartition* partition) {
  // The CPU reference also reads Q6_K, but the production embedding, dense
  // and routed kernels do not. Reject it before allocating device weights.
  const auto supported = [&](const TensorRef& t) {
    if (t.type != core::GgmlType::kQ6_K)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps) &&
           supported(l.ffn_down_exps);
  };
  if (!supported(w.token_embd) || !supported(w.output) ||
      !std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  if (partition != nullptr) {
    if (!partition->Valid() || partition->world_size > 2 ||
        partition->expert_ff != w.config.expert_ff) {
      if (error_msg != nullptr) {
        *error_msg = "TP split does not match the model's expert size";
      }
      return nullptr;
    }
    m->tp_rank_ = partition->rank;
    m->tp_world_size_ = partition->world_size;
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Under TP every trunk layer's GDN or attention heads are split across the
  // ranks; the draft block, which runs one short step at a time, is not.
  const MixerHeads all = MixerHeads::All(w.config);
  m->trunk_split_ = partition != nullptr && partition->distributed();
  m->trunk_heads_ = all;
  if (m->trunk_split_) {
    std::string why;
    if (!SplitMixersFit(w, partition->world_size, &why)) {
      if (error_msg != nullptr) {
        *error_msg = "TP head split does not fit the model: " + why;
      }
      return nullptr;
    }
    const std::uint32_t world = partition->world_size;
    m->trunk_heads_.ssm_k /= world;
    m->trunk_heads_.ssm_v /= world;
    m->trunk_heads_.attn /= world;
    m->trunk_heads_.attn_kv /= world;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{*stager,     nullptr,   conversions,
                     allocations, bytes,     max_half_cols,
                     max_q8_cols, error_msg, true,
                     0,           partition, &m->config_};
    measure.source = source;
    (void)measure.Model(w, mtp, shard_count, m->trunk_heads_, m->trunk_split_);
    if (source != nullptr)
      source->UploadDone(true);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{*stager,
              &weights,
              conversions,
              m->allocations_,
              m->bytes_,
              m->max_half_cols_,
              m->max_q8_cols_,
              error_msg,
              true,
              0,
              partition,
              &m->config_};
  up.measured = measured;
  up.source = source;
  Uploaded uploaded =
      up.Model(w, mtp, shard_count, m->trunk_heads_, m->trunk_split_);
  // The source hears of the walk's end only once its queued region reads
  // have landed, so it may free what they read into.
  bool finished = false;
  if (up.ok)
    finished = stager->Finish(error_msg);
  else if (source != nullptr)
    (void)stager->Finish(nullptr);
  if (source != nullptr)
    source->UploadDone(false);
  if (!up.ok || !finished) {
    return nullptr;
  }
  assert(up.requested == measured);
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_bytes_ = w.output.SizeBytes();
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    if (c.expand_q8) {
      ExpandQ8_0(c.source, static_cast<float*>(c.destination), c.count,
                 nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.source_bytes + kTailMargin;
  }
  return m;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
