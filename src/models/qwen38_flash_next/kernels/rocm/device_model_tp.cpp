#include "src/models/qwen38_flash_next/kernels/rocm/device_model_detail.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::qwen38_flash_next::rocm::detail {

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

/// Bytes of `elements` consecutive values of one row, or zero when the
/// count is not a whole number of quantization blocks.
std::size_t Uploader::SpanBytes(core::GgmlType type, std::size_t elements) {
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

/// A gate or up projection: this rank's rows of every expert. Each share is
/// a contiguous range of the file, so only it is read.
DeviceTensor Uploader::CopyExpertRows(const TensorRef& t) {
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
DeviceTensor Uploader::CopyExpertColumns(const TensorRef& t) {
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

/// Rows [begin, begin + count) of a matrix.
DeviceTensor Uploader::CopyRows(const TensorRef& t, std::uint32_t begin,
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
DeviceTensor Uploader::CopyColumns(const TensorRef& t, std::uint32_t begin,
                                   std::uint32_t count) {
  return GatherColumns(t, {{begin, count}});
}

/// The listed column ranges of every row, side by side in order, each on a
/// quantization-block boundary.
DeviceTensor Uploader::GatherColumns(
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

/// Rows of matrices of one type and width, in the listed order, read
/// straight from the files. With `narrow`, F32 or Q8_0 rows become F16
/// as in Stack: Q8_0 rows are expanded to F32 first.
DeviceTensor Uploader::GatherRows(const std::vector<Span>& spans, bool narrow) {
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
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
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
DeviceTensor Uploader::GatherElements(const std::vector<Span>& spans) {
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
      Fail("element gather needs an F32 vector: " + std::string(span.t->name));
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
  (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + offset, 0, kTailMargin,
                       nullptr);
  d.data = ptr;
  d.type = core::GgmlType::kF32;
  d.cols = static_cast<std::uint32_t>(count);
  d.rows = 1;
  return d;
}

/// This rank's heads of a GDN layer. Value head h reads key head h % k, so
/// a rank's k/world key heads serve the value heads in v/k groups of k/world.
void Uploader::SplitLinear(const LayerWeights& l, DeviceLayer& d) {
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
void Uploader::SplitAttention(const LayerWeights& l, DeviceLayer& d) {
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
  d.attn_out = CopyColumns(l.attn_out, static_cast<std::uint32_t>(q_first * dim),
                           static_cast<std::uint32_t>(q_local * dim));
}

/// Splits the shared expert's intermediate dimension across ranks when
/// every piece falls on a block boundary; returns false to keep it whole.
bool Uploader::SplitSharedExpert(const LayerWeights& l, DeviceLayer& d) {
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

}  // namespace gufo::models::qwen38_flash_next::rocm::detail
