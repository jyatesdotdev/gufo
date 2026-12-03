#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/device_model_detail.hpp"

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
      return core::QuantizedRowBytes(type, elements);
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
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(size);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, size);
  }
  if (Measuring()) {
    return {};
  }
  allocations.push_back(ptr);
  bytes += size + kTailMargin;
  const std::uint32_t peer_begin = partition->ff_count * (1U - partition->rank);
  const std::size_t expert_bytes = t.rows * row_bytes;
  if (role != UploadRole::kAllocOnly) {
    if (t.shard != kHostShard && expert_bytes <= (16ULL << 20)) {
      const hip::WeightUpload::ColumnRange local_range{
          partition->ff_begin * row_bytes, share};
      const hip::WeightUpload::ColumnRange peer_range{peer_begin * row_bytes,
                                                      share};
      const std::span<const hip::WeightUpload::ColumnRange> peer_span =
          peer_ptr != nullptr
              ? std::span(&peer_range, 1)
              : std::span<const hip::WeightUpload::ColumnRange>{};
      if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, t.experts,
                              expert_bytes, {&local_range, 1}, ptr, error,
                              peer_span, peer_ptr)) {
        Fail("upload failed for " + std::string(t.name) +
             (error != nullptr ? ": " + *error : std::string()));
        return {};
      }
    } else {
      for (std::uint64_t e = 0; e < t.experts; ++e) {
        const std::uint64_t first_row = e * t.rows + partition->ff_begin;
        if (!Source(t, share, static_cast<std::uint8_t*>(ptr) + e * share,
                    first_row * row_bytes)) {
          Fail("upload failed for " + std::string(t.name) +
               (error != nullptr ? ": " + *error : std::string()));
          return {};
        }
        if (peer_ptr != nullptr) {
          const std::uint64_t peer_row = e * t.rows + peer_begin;
          if (!Source(t, share,
                      static_cast<std::uint8_t*>(peer_ptr) + e * share,
                      peer_row * row_bytes)) {
            Fail("upload failed for " + std::string(t.name) +
                 (error != nullptr ? ": " + *error : std::string()));
            return {};
          }
        }
      }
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
  const std::uint32_t peer_begin = partition->ff_count * (1U - partition->rank);
  return CopySplitColumns(t, partition->ff_begin, peer_begin,
                          partition->ff_count);
}

/// Rows [begin, begin + count) of a matrix, and optionally the peer rank's
/// rows `[peer_begin, peer_begin + count)` when cooperatively staging.
DeviceTensor Uploader::CopySplitRows(const TensorRef& t, std::uint32_t begin,
                                     std::uint32_t peer_begin,
                                     std::uint32_t count) {
  if (role != UploadRole::kReadAndStage && role != UploadRole::kAllocOnly) {
    const std::size_t row_bytes = t.RowBytes();
    DeviceTensor d = CopyRange(t, static_cast<std::uint64_t>(begin) * row_bytes,
                               static_cast<std::size_t>(count) * row_bytes, 1);
    d.rows = count;
    return d;
  }
  return GatherRows({{&t, begin, count}}, {{&t, peer_begin, count}}, false);
}

/// Columns [begin, begin + count) of every row (of every stacked expert),
/// split on a quantization-block boundary without dequantizing or changing
/// any weight.
DeviceTensor Uploader::CopySplitColumns(const TensorRef& t, std::uint32_t begin,
                                        std::uint32_t peer_begin,
                                        std::uint32_t count) {
  return GatherColumns(t, {{begin, count}}, {{peer_begin, count}});
}

/// The listed column ranges of every row, side by side in order, each on a
/// quantization-block boundary.
DeviceTensor Uploader::GatherColumns(
    const TensorRef& t,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& ranges,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& peer_ranges) {
  DeviceTensor d;
  if (t.empty() || !ok || RejectFormat(t)) {
    return d;
  }
  const std::size_t row_bytes = t.RowBytes();
  std::size_t part_row = 0;
  std::uint32_t cols = 0;
  std::vector<hip::WeightUpload::ColumnRange> col_ranges;
  col_ranges.reserve(ranges.size());
  for (const auto& [begin, count] : ranges) {
    const std::size_t span = SpanBytes(t.type, count);
    if ((begin != 0 && SpanBytes(t.type, begin) == 0) || span == 0 ||
        begin + count > t.cols) {
      Fail("column ranges are not whole quantization blocks: " +
           std::string(t.name));
      return {};
    }
    col_ranges.push_back({begin == 0 ? 0 : SpanBytes(t.type, begin), span});
    part_row += span;
    cols += count;
  }
  std::vector<hip::WeightUpload::ColumnRange> peer_col_ranges;
  if (role == UploadRole::kReadAndStage) {
    std::size_t peer_part_row = 0;
    peer_col_ranges.reserve(peer_ranges.size());
    for (const auto& [begin, count] : peer_ranges) {
      const std::size_t span = SpanBytes(t.type, count);
      if ((begin != 0 && SpanBytes(t.type, begin) == 0) || span == 0 ||
          begin + count > t.cols) {
        Fail("peer column ranges are not whole quantization blocks: " +
             std::string(t.name));
        return {};
      }
      peer_col_ranges.push_back(
          {begin == 0 ? 0 : SpanBytes(t.type, begin), span});
      peer_part_row += span;
    }
    if (peer_part_row != part_row) {
      Fail("peer column split size mismatch for " + std::string(t.name));
      return {};
    }
  }
  if (row_bytes == 0 || t.cols > std::numeric_limits<std::uint32_t>::max() ||
      t.rows > std::numeric_limits<std::uint32_t>::max() ||
      t.experts > std::numeric_limits<std::uint32_t>::max()) {
    Fail("column split geometry is invalid for " + std::string(t.name));
    return {};
  }
  const std::size_t rows = t.rows * t.experts;
  const std::size_t part_bytes = part_row * rows;
  void* ptr = nullptr;
  if (Allocate(&ptr, part_bytes + kTailMargin) != hipSuccess) {
    FailAllocation(t.name, part_bytes + kTailMargin);
    return {};
  }
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(part_bytes);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, part_bytes);
  }
  d.data = ptr;
  d.type = t.type;
  d.cols = cols;
  d.rows = static_cast<std::uint32_t>(t.rows);
  d.experts = static_cast<std::uint32_t>(t.experts);
  if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
  }
  if (t.type == core::GgmlType::kQ8_0 && d.experts == 1) {
    max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
  }
  if (Measuring()) {
    return d;
  }
  allocations.push_back(d.data);
  bytes += part_bytes + kTailMargin;
  if (role != UploadRole::kAllocOnly) {
    if (t.shard == kHostShard) {
      std::vector<std::uint8_t> packed(part_bytes);
      const auto* src_base = static_cast<const std::uint8_t*>(t.data);
      for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* src_row = src_base + r * row_bytes;
        std::uint8_t* dst_row = packed.data() + r * part_row;
        for (const auto& range : col_ranges) {
          std::memcpy(dst_row, src_row + range.src_offset, range.bytes);
          dst_row += range.bytes;
        }
      }
      if (hipMemcpy(d.data, packed.data(), part_bytes, hipMemcpyHostToDevice) !=
          hipSuccess) {
        Fail("column split copy failed for " + std::string(t.name));
        return {};
      }
    } else if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, rows,
                                   row_bytes, col_ranges, d.data, error,
                                   peer_col_ranges, peer_ptr)) {
      Fail("column split upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return {};
    }
  }
  (void)hipMemsetAsync(static_cast<std::uint8_t*>(d.data) + part_bytes, 0,
                       kTailMargin, nullptr);
  return d;
}

/// Rows of matrices of one type and width, in the listed order, read
/// straight from the files. With `narrow`, F32 or Q8_0 rows become F16
/// as in Stack: Q8_0 rows are expanded to F32 first.
DeviceTensor Uploader::GatherRows(const std::vector<Span>& spans,
                                  const std::vector<Span>& peer_spans,
                                  bool narrow) {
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
  if (role == UploadRole::kReadAndStage) {
    std::uint64_t peer_rows = 0;
    for (const Span& span : peer_spans) {
      if (span.t->empty() || span.t->type != first.type ||
          span.t->cols != first.cols || span.t->experts != 1 ||
          span.begin + span.count > span.t->rows) {
        Fail("peer row gather geometry is invalid: " +
             std::string(span.t->name));
        return d;
      }
      peer_rows += span.count;
    }
    if (peer_rows != rows) {
      Fail("peer row gather size mismatch");
      return d;
    }
  }
  void* ptr = nullptr;
  if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
    Fail("hipMalloc failed for gathered tensor");
    return d;
  }
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(size);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, size);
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
  if (role != UploadRole::kAllocOnly) {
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
    if (peer_ptr != nullptr) {
      std::size_t peer_off = 0;
      for (const Span& span : peer_spans) {
        if (!Source(*span.t, span.count * row_bytes,
                    static_cast<std::uint8_t*>(peer_ptr) + peer_off,
                    span.begin * row_bytes)) {
          Fail("upload failed for " + std::string(span.t->name));
          return d;
        }
        peer_off += span.count * row_bytes;
      }
    }
  }
  d.type = first.type;
  d.cols = static_cast<std::uint32_t>(first.cols);
  d.rows = static_cast<std::uint32_t>(rows);
  if (!narrow) {
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    if (d.type == core::GgmlType::kBF16 || d.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    }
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
DeviceTensor Uploader::GatherElements(const std::vector<Span>& spans,
                                      const std::vector<Span>& peer_spans) {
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
  const std::size_t total_bytes = count * sizeof(float);
  if (role == UploadRole::kReadAndStage) {
    std::uint64_t peer_count = 0;
    for (const Span& span : peer_spans) {
      if (span.t->empty() || span.t->type != core::GgmlType::kF32 ||
          span.t->rows != 1 || span.begin + span.count > span.t->cols) {
        Fail("peer element gather geometry is invalid: " +
             std::string(span.t->name));
        return d;
      }
      peer_count += span.count;
    }
    if (peer_count != count) {
      Fail("peer element gather size mismatch");
      return d;
    }
  }
  void* ptr = nullptr;
  if (Allocate(&ptr, total_bytes + kTailMargin) != hipSuccess) {
    Fail("hipMalloc failed for gathered vector");
    return d;
  }
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(total_bytes);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, total_bytes);
  }
  if (Measuring())
    return d;
  allocations.push_back(ptr);
  bytes += total_bytes + kTailMargin;
  if (role != UploadRole::kAllocOnly) {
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
    if (peer_ptr != nullptr) {
      std::size_t peer_off = 0;
      for (const Span& span : peer_spans) {
        if (!Source(*span.t, span.count * sizeof(float),
                    static_cast<std::uint8_t*>(peer_ptr) + peer_off,
                    span.begin * sizeof(float))) {
          Fail("upload failed for " + std::string(span.t->name));
          return d;
        }
        peer_off += span.count * sizeof(float);
      }
    }
  }
  (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + total_bytes, 0,
                       kTailMargin, nullptr);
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
  const std::uint64_t groups = c.ssm_num_v_heads / k;
  struct LinearPlan {
    std::vector<Span> in;
    std::vector<Span> alpha_beta;
    std::vector<Span> conv;
    std::vector<Span> dt;
    std::vector<Span> a;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out_columns;
  };
  const auto plan_for = [&](std::uint32_t rank) {
    LinearPlan p;
    const std::uint64_t first = k_local * rank;
    std::vector<Span> qkv{{&l.ssm_qkv, first * dim, k_local * dim},
                          {&l.ssm_qkv, (k + first) * dim, k_local * dim}};
    std::vector<Span> z, alpha, beta;
    for (std::uint64_t g = 0; g < groups; ++g) {
      const std::uint64_t head = g * k + first;
      qkv.push_back({&l.ssm_qkv, (2 * k + head) * dim, k_local * dim});
      z.push_back({&l.ssm_gate, head * dim, k_local * dim});
      alpha.push_back({&l.ssm_alpha, head, k_local});
      beta.push_back({&l.ssm_beta, head, k_local});
      p.out_columns.emplace_back(static_cast<std::uint32_t>(head * dim),
                                 static_cast<std::uint32_t>(k_local * dim));
    }
    for (const Span& span : qkv) {
      p.conv.push_back({&l.ssm_conv1d, span.begin, span.count});
    }
    p.in = std::move(qkv);
    p.in.insert(p.in.end(), z.begin(), z.end());
    p.alpha_beta = alpha;
    p.alpha_beta.insert(p.alpha_beta.end(), beta.begin(), beta.end());
    for (const Span& span : alpha) {
      p.dt.push_back({&l.ssm_dt, span.begin, span.count});
      p.a.push_back({&l.ssm_a, span.begin, span.count});
    }
    return p;
  };
  const LinearPlan local = plan_for(partition->rank);
  const LinearPlan peer = role == UploadRole::kReadAndStage
                              ? plan_for(1U - partition->rank)
                              : LinearPlan{};
  d.ssm_in = GatherRows(local.in, peer.in, false);
  // Match Stack: expand Q8_0 rows before narrowing them to F16.
  d.ssm_alpha_beta = GatherRows(local.alpha_beta, peer.alpha_beta, true);
  d.ssm_conv1d = GatherRows(local.conv, peer.conv, false);
  d.ssm_dt = GatherElements(local.dt, peer.dt);
  d.ssm_a = GatherElements(local.a, peer.a);
  d.ssm_norm = Copy(l.ssm_norm);
  d.ssm_out = GatherColumns(l.ssm_out, local.out_columns, peer.out_columns);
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
  const std::uint64_t peer_kv_first = kv_local * (1U - partition->rank);
  const std::uint64_t peer_q_first = q_local * (1U - partition->rank);
  // Query rows interleave each head's query and output gate.
  d.attn_qkv =
      GatherRows({{&l.attn_q, q_first * 2 * dim, q_local * 2 * dim},
                  {&l.attn_k, kv_first * dim, kv_local * dim},
                  {&l.attn_v, kv_first * dim, kv_local * dim}},
                 {{&l.attn_q, peer_q_first * 2 * dim, q_local * 2 * dim},
                  {&l.attn_k, peer_kv_first * dim, kv_local * dim},
                  {&l.attn_v, peer_kv_first * dim, kv_local * dim}},
                 false);
  d.attn_out =
      CopySplitColumns(l.attn_out, static_cast<std::uint32_t>(q_first * dim),
                       static_cast<std::uint32_t>(peer_q_first * dim),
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
  const auto peer_begin = share * (1U - partition->rank);
  if (SpanBytes(l.shexp_down.type, share) == 0) {
    return false;
  }
  d.shexp_gate = CopySplitRows(l.shexp_gate, begin, peer_begin, share);
  d.shexp_up = CopySplitRows(l.shexp_up, begin, peer_begin, share);
  d.shexp_down = CopySplitColumns(l.shexp_down, begin, peer_begin, share);
  d.shexp_split = true;
  return true;
}

}  // namespace gufo::models::qwen38_flash_next::rocm::detail
