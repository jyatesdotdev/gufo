#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model_detail.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/weight_source.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

namespace flash_next = ext::qwen::flash_next;

namespace detail {

bool Uploader::Source(const TensorRef& t, std::size_t size, void* device,
                      std::uint64_t relative_offset) {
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

DeviceTensor Uploader::CopyFormat(const TensorRef& t,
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

bool Uploader::RejectFormat(const TensorRef& t) {
  if (t.format_state == nullptr)
    return false;
  Fail("encoded tensor " + std::string(t.name) +
       " is only supported on a stage-run projection");
  return true;
}

void Uploader::FailAllocation(std::string_view name, std::size_t size) {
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

void Uploader::Fail(const std::string& message) {
  if (ok && error != nullptr) {
    *error = message;
  }
  ok = false;
}

hipError_t Uploader::Allocate(void** pointer, std::size_t size) {
  requested += size;
  if (Measuring()) {
    return hipSuccess;
  }
  return weights->Allocate(pointer, size);
}

DeviceTensor Uploader::Projection(const TensorRef& t,
                                  const flash_next::UploadHint& hint) {
  if (t.empty() || !ok)
    return {};
  if (t.format_state != nullptr)
    return CopyFormat(t, hint);
  return Copy(t);
}

DeviceTensor Uploader::CopyRange(const TensorRef& t,
                                 std::uint64_t relative_offset,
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
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(size);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, size);
  }
  if (Measuring()) {
    return d;
  }
  allocations.push_back(ptr);
  bytes += size + kTailMargin;
  if (role != UploadRole::kAllocOnly) {
    if (t.shard == kHostShard) {
      if (!Source(t, size, ptr, relative_offset) ||
          (peer_ptr != nullptr &&
           !Source(t, size, peer_ptr, relative_offset))) {
        Fail("upload failed for " + std::string(t.name) +
             (error != nullptr ? ": " + *error : std::string()));
        return d;
      }
    } else if (!stager.CopyDual(shard_base + t.shard,
                                t.file_offset + relative_offset, size, ptr,
                                peer_ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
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

DeviceTensor Uploader::Copy(const TensorRef& t) {
  if (t.empty() || !ok) {
    return {};
  }
  return CopyRange(t, 0, t.SizeBytes(), static_cast<std::uint32_t>(t.experts));
}

/// Uploads a narrow projection the quantized tier does not cover (the
/// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
/// expanded once the disk pipeline drains, so it runs the F32 kernels with
/// its dequantized values instead of quantizing their activations. A BF16
/// tensor is widened exactly on the host (see HcInjectUploadFor).
DeviceTensor Uploader::CopyF32(const TensorRef& t) {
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

DeviceTensor Uploader::UploadWidened(const TensorRef& t) {
  DeviceTensor d;
  const std::size_t count = t.cols * t.rows * t.experts;
  const std::size_t total_bytes = count * sizeof(float);
  void* f32 = nullptr;
  if (Allocate(&f32, total_bytes + kTailMargin) != hipSuccess) {
    FailAllocation(t.name, total_bytes + kTailMargin);
    return d;
  }
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(total_bytes);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(f32, total_bytes);
  }
  if (Measuring()) {
    return d;
  }
  allocations.push_back(f32);
  bytes += total_bytes + kTailMargin;
  if (role != UploadRole::kAllocOnly) {
    std::vector<float> host(count);
    WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    if (hipMemcpy(f32, host.data(), total_bytes, hipMemcpyHostToDevice) !=
            hipSuccess ||
        (peer_ptr != nullptr &&
         hipMemcpy(peer_ptr, host.data(), total_bytes, hipMemcpyHostToDevice) !=
             hipSuccess)) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
  }
  if (hipMemset(static_cast<std::uint8_t*>(f32) + total_bytes, 0,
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
void Uploader::SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                                  DeviceTensor& hidden) {
  if (t.empty() || !ok || RejectFormat(t))
    return;
  if (t.rows == 0 || t.cols % 2 != 0) {
    Fail("MTP projection geometry is invalid");
    return;
  }
  const std::size_t half_cols = t.cols / 2;
  const std::size_t half_row_bytes = SpanBytes(t.type, half_cols);
  const std::size_t full_row_bytes = t.RowBytes();
  if (half_row_bytes == 0 || full_row_bytes != half_row_bytes * 2) {
    Fail("MTP projection split is not on a block boundary");
    return;
  }
  const std::size_t part_bytes = half_row_bytes * t.rows;
  void* peer_dst[2]{nullptr, nullptr};
  for (std::uint32_t part = 0; part < 2; ++part) {
    auto& dst = part == 0 ? embedding : hidden;
    dst.type = t.type;
    dst.cols = static_cast<std::uint32_t>(half_cols);
    dst.rows = static_cast<std::uint32_t>(t.rows);
    dst.experts = 1;
    if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
      Fail("MTP split projection allocation failed");
      return;
    }
    if (role == UploadRole::kReadAndStage) {
      peer_dst[part] = StagePeer(part_bytes);
    } else if (role == UploadRole::kAllocOnly) {
      RecordRecv(dst.data, part_bytes);
    }
    if (dst.type == core::GgmlType::kBF16 || dst.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, dst.cols);
    }
    if (dst.type == core::GgmlType::kQ8_0) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, dst.cols);
    }
  }
  if (Measuring()) {
    return;
  }
  allocations.push_back(embedding.data);
  allocations.push_back(hidden.data);
  bytes += 2 * (part_bytes + kTailMargin);
  (void)hipMemsetAsync(static_cast<std::uint8_t*>(embedding.data) + part_bytes,
                       0, kTailMargin, nullptr);
  (void)hipMemsetAsync(static_cast<std::uint8_t*>(hidden.data) + part_bytes, 0,
                       kTailMargin, nullptr);
  if (role == UploadRole::kAllocOnly) {
    return;
  }
  if (t.shard == kHostShard) {
    std::vector<std::uint8_t> part_buf(part_bytes);
    for (std::uint32_t part = 0; part < 2; ++part) {
      void* dst_ptr = part == 0 ? embedding.data : hidden.data;
      const auto* src =
          static_cast<const std::uint8_t*>(t.data) + part * half_row_bytes;
      for (std::uint64_t r = 0; r < t.rows; ++r) {
        std::memcpy(part_buf.data() + r * half_row_bytes,
                    src + r * full_row_bytes, half_row_bytes);
      }
      if (hipMemcpy(dst_ptr, part_buf.data(), part_bytes,
                    hipMemcpyHostToDevice) != hipSuccess ||
          (peer_dst[part] != nullptr &&
           hipMemcpy(peer_dst[part], part_buf.data(), part_bytes,
                     hipMemcpyHostToDevice) != hipSuccess)) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    return;
  }
  const hip::WeightUpload::ColumnRange r0{0, half_row_bytes};
  const hip::WeightUpload::ColumnRange r1{half_row_bytes, half_row_bytes};
  if (role == UploadRole::kReadAndStage) {
    if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, t.rows,
                            full_row_bytes, {&r0, 1}, embedding.data, error,
                            {&r0, 1}, peer_dst[0]) ||
        !stager.CopyColumns(shard_base + t.shard, t.file_offset, t.rows,
                            full_row_bytes, {&r1, 1}, hidden.data, error,
                            {&r1, 1}, peer_dst[1])) {
      Fail("MTP split projection upload failed");
    }
    return;
  }
  if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, t.rows,
                          full_row_bytes, {&r0, 1}, embedding.data, error,
                          {&r1, 1}, hidden.data)) {
    Fail("MTP split projection upload failed");
  }
}

/// Uploads matrices of one type stacked along rows; every input shares
/// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
/// unquantized projections) is narrowed to F16, which the wide-batch GEMM
/// tier runs at speed. A Q8_0 stack merges projections of one input into
/// a single decode GEMV, unless `expand_q8` asks for the F32 stack's F16
/// route over its dequantized values.
DeviceTensor Uploader::Stack(std::initializer_list<const TensorRef*> parts,
                             bool expand_q8) {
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
  void* peer_ptr = nullptr;
  if (role == UploadRole::kReadAndStage) {
    peer_ptr = StagePeer(size);
  } else if (role == UploadRole::kAllocOnly) {
    RecordRecv(ptr, size);
  }
  if (!Measuring()) {
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (role != UploadRole::kAllocOnly) {
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (t->shard == kHostShard) {
          if (!Source(*t, t->SizeBytes(),
                      static_cast<std::uint8_t*>(ptr) + offset) ||
              (peer_ptr != nullptr &&
               !Source(*t, t->SizeBytes(),
                       static_cast<std::uint8_t*>(peer_ptr) + offset))) {
            Fail("upload failed for " + std::string(t->name));
            return d;
          }
        } else if (!stager.CopyDual(
                       shard_base + t->shard, t->file_offset, t->SizeBytes(),
                       static_cast<std::uint8_t*>(ptr) + offset,
                       peer_ptr != nullptr
                           ? static_cast<std::uint8_t*>(peer_ptr) + offset
                           : nullptr,
                       error)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
  }
  if (type == core::GgmlType::kQ8_0 && !expand_q8) {
    if (Measuring()) {
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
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

DeviceMixer Uploader::Mixer(const HcMixer& m) {
  return {Copy(m.norm), Copy(m.down), Copy(m.up), CopyF32(m.inject)};
}

/// `heads` are the layer's heads on this rank; fewer than all split its
/// GDN or attention block.
DeviceLayer Uploader::Layer(const LayerWeights& l, const MixerHeads& heads,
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
  SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding, d.nextn_fc_hidden);
  if (!l.nextn_fc_embedding.empty()) {
    d.nextn_fc_embedding = Projection(l.nextn_fc_embedding);
    d.nextn_fc_hidden = Projection(l.nextn_fc_hidden);
  }
  d.nextn_head = Mixer(l.nextn_head);
  return d;
}

void Uploader::UploadTop(const ModelWeights& w, Uploaded& u) {
  shard_base = 0;
  u.token_embd = Copy(w.token_embd);
  u.output =
      w.output.format_state == nullptr && w.output.data == w.token_embd.data
          ? u.token_embd
          : Projection(w.output);
  u.hc_head = Mixer(w.hc_head);
}

void Uploader::UploadLayer(const ModelWeights& w, std::uint32_t index,
                           const MixerHeads& heads, bool split, Uploaded& u) {
  shard_base = 0;
  u.layers[index] = Layer(w.layers[index], heads, split);
}

void Uploader::UploadMtp(const ModelWeights& w, const MtpWeights& mtp,
                         std::uint32_t trunk_shards, Uploaded& u) {
  shard_base = trunk_shards;
  u.mtp = Layer(mtp.block, MixerHeads::All(w.config), false);
}

Uploaded Uploader::Model(const ModelWeights& w, const MtpWeights* mtp,
                         std::uint32_t trunk_shards, const MixerHeads& heads,
                         bool split) {
  Uploaded u;
  UploadTop(w, u);
  u.layers.resize(w.layers.size());
  for (std::uint32_t i = 0; i < w.layers.size(); ++i) {
    UploadLayer(w, i, heads, split, u);
    if (!ok) {
      return u;
    }
  }
  if (mtp != nullptr) {
    UploadMtp(w, *mtp, trunk_shards, u);
  }
  return u;
}

}  // namespace detail

namespace {

bool DiskTensorOnly(const TensorRef& t) noexcept {
  return t.empty() || (t.shard != kHostShard && t.format_state == nullptr);
}

bool DiskMixerOnly(const HcMixer& m) noexcept {
  return DiskTensorOnly(m.norm) && DiskTensorOnly(m.down) &&
         DiskTensorOnly(m.up) && DiskTensorOnly(m.inject);
}

bool DiskLayerOnly(const LayerWeights& l) noexcept {
  return DiskMixerOnly(l.hc_attn) && DiskMixerOnly(l.hc_ffn) &&
         DiskTensorOnly(l.ssm_qkv) && DiskTensorOnly(l.ssm_gate) &&
         DiskTensorOnly(l.ssm_conv1d) && DiskTensorOnly(l.ssm_alpha) &&
         DiskTensorOnly(l.ssm_beta) && DiskTensorOnly(l.ssm_dt) &&
         DiskTensorOnly(l.ssm_a) && DiskTensorOnly(l.ssm_norm) &&
         DiskTensorOnly(l.ssm_out) && DiskTensorOnly(l.attn_q) &&
         DiskTensorOnly(l.attn_k) && DiskTensorOnly(l.attn_v) &&
         DiskTensorOnly(l.attn_out) && DiskTensorOnly(l.attn_q_norm) &&
         DiskTensorOnly(l.attn_k_norm) && DiskTensorOnly(l.indexer_q) &&
         DiskTensorOnly(l.indexer_k) && DiskTensorOnly(l.indexer_q_norm) &&
         DiskTensorOnly(l.indexer_k_norm) && DiskTensorOnly(l.ple_key) &&
         DiskTensorOnly(l.ple_value) && DiskTensorOnly(l.ple_norm_key) &&
         DiskTensorOnly(l.ple_norm_query) && DiskTensorOnly(l.ple_norm_conv) &&
         DiskTensorOnly(l.ple_conv1d) && DiskTensorOnly(l.router) &&
         DiskTensorOnly(l.ffn_gate_exps) && DiskTensorOnly(l.ffn_up_exps) &&
         DiskTensorOnly(l.ffn_down_exps) && DiskTensorOnly(l.shexp_gate_inp) &&
         DiskTensorOnly(l.shexp_gate) && DiskTensorOnly(l.shexp_up) &&
         DiskTensorOnly(l.shexp_down) && DiskTensorOnly(l.nextn_enorm) &&
         DiskTensorOnly(l.nextn_hnorm) && DiskTensorOnly(l.nextn_eh_proj) &&
         DiskTensorOnly(l.nextn_fc_embedding) &&
         DiskTensorOnly(l.nextn_fc_hidden) && DiskMixerOnly(l.nextn_head);
}

bool DiskModelOnly(const ModelWeights& w, const MtpWeights* mtp) noexcept {
  return DiskTensorOnly(w.token_embd) && DiskTensorOnly(w.output) &&
         DiskMixerOnly(w.hc_head) &&
         std::all_of(w.layers.begin(), w.layers.end(), DiskLayerOnly) &&
         (mtp == nullptr || DiskLayerOnly(mtp->block));
}

struct DeviceScratch {
  void* ptr{nullptr};
  DeviceScratch() = default;
  ~DeviceScratch() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
  DeviceScratch(const DeviceScratch&) = delete;
  DeviceScratch& operator=(const DeviceScratch&) = delete;
};

struct StreamGuard {
  hipStream_t stream{nullptr};
  StreamGuard() = default;
  ~StreamGuard() {
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;
};

bool ProbeDiskMbps(hip::WeightUpload& stager,
                   std::span<const core::GgufMappedRegion> shards, double* mbps,
                   std::string* error_msg) {
  std::uint32_t best_shard = 0;
  for (std::uint32_t i = 1; i < shards.size(); ++i) {
    if (shards[i].size > shards[best_shard].size) {
      best_shard = i;
    }
  }
  const std::uint64_t shard_size = shards[best_shard].size;
  const std::size_t probe_bytes = static_cast<std::size_t>(
      std::min<std::uint64_t>(256ULL << 20, shard_size));
  std::uint64_t probe_offset =
      shard_size >= (1ULL << 30) ? (512ULL << 20) : 0ULL;
  if (probe_offset + probe_bytes > shard_size) {
    probe_offset = 0;
  }
  DeviceScratch buf;
  if (hip::AllocateDevice(&buf.ptr, probe_bytes) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "disk speed probe device allocation failed";
    }
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (!stager.Copy(best_shard, probe_offset, probe_bytes, buf.ptr, error_msg) ||
      !stager.Finish(error_msg)) {
    return false;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec =
      std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
  *mbps = static_cast<double>(probe_bytes) / 1.0e6 / sec;
  return true;
}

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
    if (hipMalloc(&q4k, bytes + detail::kTailMargin) != hipSuccess)
      return fail("device allocation failed for the Q4_K draft head");
    allocations_.push_back(q4k);
    bytes_ += bytes + detail::kTailMargin;
    QuantizeQ8_0ToQ4K(head.data, q4k, prefix_rows, head.cols, nullptr);
    if (hipMemsetAsync(static_cast<std::uint8_t*>(q4k) + bytes, 0,
                       detail::kTailMargin, nullptr) != hipSuccess ||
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
    const distributed::TpPartition* partition, Communicator* communicator) {
  const auto trunk = source.Regions(false);
  std::vector<core::GgufMappedRegion> shards(trunk.begin(), trunk.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    const auto extra = source.Regions(true);
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, &source,
                      error_msg, partition, communicator);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg, const distributed::TpPartition* partition,
    Communicator* communicator) {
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
                      error_msg, partition, communicator);
}

std::unique_ptr<DeviceModel> DeviceModel::UploadShards(
    const ModelWeights& w, const MtpWeights* mtp,
    std::vector<core::GgufMappedRegion> shards, std::uint32_t shard_count,
    flash_next::WeightSource* source, std::string* error_msg,
    const distributed::TpPartition* partition, Communicator* communicator) {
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
    if (!detail::SplitMixersFit(w, partition->world_size, &why)) {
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
    std::vector<detail::Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    detail::Uploader measure{*stager,     nullptr,   conversions,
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
  std::vector<detail::Conversion> conversions;
  detail::Uploader up{*stager,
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
  detail::Uploaded uploaded;
  const bool can_cooperate = partition != nullptr && partition->distributed() &&
                             communicator != nullptr &&
                             communicator->SupportsBulkTransfer() &&
                             !shards.empty() && DiskModelOnly(w, mtp);
  if (!can_cooperate) {
    uploaded = up.Model(w, mtp, shard_count, m->trunk_heads_, m->trunk_split_);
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
  } else {
    const auto load_start = std::chrono::steady_clock::now();
    const std::uint32_t num_layers =
        static_cast<std::uint32_t>(w.layers.size());
    double local_mbps = 0.0;
    double peer_mbps = 0.0;
    std::uint32_t split_layer = num_layers / 2;
    std::uint32_t top_owner = 0;
    if (measured >= (64ULL << 20)) {
      if (!ProbeDiskMbps(*stager, shards, &local_mbps, error_msg) ||
          !communicator->TransferBulk(&local_mbps, sizeof(double), false,
                                      &peer_mbps, sizeof(double), false,
                                      nullptr, error_msg)) {
        if (source != nullptr)
          source->UploadDone(false);
        return nullptr;
      }
      const double r0_mbps = partition->rank == 0 ? local_mbps : peer_mbps;
      const double r1_mbps = partition->rank == 0 ? peer_mbps : local_mbps;
      if (r0_mbps >= 2.5 * r1_mbps) {
        split_layer = num_layers;
        top_owner = 0;
      } else if (r1_mbps >= 2.5 * r0_mbps) {
        split_layer = 0;
        top_owner = 1;
      } else {
        split_layer = num_layers / 2;
        top_owner = r0_mbps >= r1_mbps ? 0U : 1U;
      }
    }

    enum class UnitKind { kTop, kLayer, kMtp };
    struct UnitSpec {
      UnitKind kind{UnitKind::kTop};
      std::uint32_t layer{0};
      std::size_t peer_bytes{0};
    };
    auto measure_unit = [&](UnitKind kind, std::uint32_t layer_idx) {
      std::vector<detail::Conversion> dummy_conv;
      std::vector<void*> dummy_alloc;
      std::size_t dummy_bytes = 0;
      std::size_t dummy_half = 1;
      std::size_t dummy_q8 = 32;
      detail::Uploader mu{*stager,     nullptr,    dummy_conv, dummy_alloc,
                          dummy_bytes, dummy_half, dummy_q8,   error_msg,
                          true,        0,          partition,  &m->config_};
      mu.role = detail::UploadRole::kAllocOnly;
      detail::Uploaded dummy_u;
      dummy_u.layers.resize(w.layers.size());
      if (kind == UnitKind::kTop) {
        mu.UploadTop(w, dummy_u);
      } else if (kind == UnitKind::kLayer) {
        mu.UploadLayer(w, layer_idx, m->trunk_heads_, m->trunk_split_, dummy_u);
      } else {
        mu.UploadMtp(w, *mtp, shard_count, dummy_u);
      }
      return UnitSpec{kind, layer_idx, mu.peer_offset};
    };

    std::vector<UnitSpec> my_units;
    std::vector<UnitSpec> peer_units;
    auto push_unit = [&](UnitSpec spec, std::uint32_t owner) {
      if (owner == partition->rank) {
        my_units.push_back(spec);
      } else {
        peer_units.push_back(spec);
      }
    };
    push_unit(measure_unit(UnitKind::kTop, 0), top_owner);
    for (std::uint32_t i = 0; i < num_layers; ++i) {
      push_unit(measure_unit(UnitKind::kLayer, i), i < split_layer ? 0U : 1U);
    }
    if (mtp != nullptr) {
      push_unit(measure_unit(UnitKind::kMtp, 0), top_owner);
    }

    std::size_t max_send_bytes = 0;
    for (const auto& u : my_units) {
      max_send_bytes = std::max(max_send_bytes, u.peer_bytes);
    }
    std::size_t max_recv_bytes = 0;
    for (const auto& u : peer_units) {
      max_recv_bytes = std::max(max_recv_bytes, u.peer_bytes);
    }
    const std::size_t steps = std::max(my_units.size(), peer_units.size());
    std::array<DeviceScratch, 2> send_bufs{};
    std::array<DeviceScratch, 2> recv_bufs{};
    if (max_send_bytes > 0) {
      if (hip::AllocateDevice(&send_bufs[0].ptr, max_send_bytes) !=
              hipSuccess ||
          (steps > 1 && my_units.size() > 1 &&
           hip::AllocateDevice(&send_bufs[1].ptr, max_send_bytes) !=
               hipSuccess)) {
        if (error_msg != nullptr) {
          *error_msg = "TP2 staging send buffer allocation failed";
        }
        if (source != nullptr)
          source->UploadDone(false);
        return nullptr;
      }
    }
    if (max_recv_bytes > 0) {
      if (hip::AllocateDevice(&recv_bufs[0].ptr, max_recv_bytes) !=
              hipSuccess ||
          (steps > 1 && !my_units.empty() &&
           hip::AllocateDevice(&recv_bufs[1].ptr, max_recv_bytes) !=
               hipSuccess)) {
        if (error_msg != nullptr) {
          *error_msg = "TP2 staging receive buffer allocation failed";
        }
        if (source != nullptr)
          source->UploadDone(false);
        return nullptr;
      }
    }
    StreamGuard rdma_stream;
    StreamGuard scatter_stream;
    if (hipStreamCreateWithFlags(&rdma_stream.stream, hipStreamNonBlocking) !=
            hipSuccess ||
        hipStreamCreateWithFlags(&scatter_stream.stream,
                                 hipStreamNonBlocking) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = "TP2 transfer stream creation failed";
      }
      if (source != nullptr)
        source->UploadDone(false);
      return nullptr;
    }

    uploaded.layers.resize(w.layers.size());
    auto run_unit = [&](const UnitSpec& spec) {
      if (spec.kind == UnitKind::kTop) {
        up.UploadTop(w, uploaded);
      } else if (spec.kind == UnitKind::kLayer) {
        up.UploadLayer(w, spec.layer, m->trunk_heads_, m->trunk_split_,
                       uploaded);
      } else {
        up.UploadMtp(w, *mtp, shard_count, uploaded);
      }
    };

    struct RdmaWorker {
      Communicator* comm;
      hipStream_t stream;
      std::mutex mu;
      std::condition_variable cv;
      bool has_job{false};
      bool done{false};
      bool stop{false};
      const void* send_ptr{nullptr};
      std::size_t send_bytes{0};
      void* recv_ptr{nullptr};
      std::size_t recv_bytes{0};
      bool job_ok{true};
      std::string job_error;
      std::thread worker;

      RdmaWorker(Communicator* c, hipStream_t s) : comm(c), stream(s) {
        worker = std::thread([this] { Loop(); });
      }
      ~RdmaWorker() {
        {
          std::lock_guard lk(mu);
          stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) {
          worker.join();
        }
      }
      void Submit(const void* sptr, std::size_t sbytes, void* rptr,
                  std::size_t rbytes) {
        {
          std::lock_guard lk(mu);
          send_ptr = sptr;
          send_bytes = sbytes;
          recv_ptr = rptr;
          recv_bytes = rbytes;
          done = false;
          has_job = true;
        }
        cv.notify_all();
      }
      bool Wait(std::string* err) {
        std::unique_lock lk(mu);
        cv.wait(lk, [this] { return done; });
        if (!job_ok && err != nullptr) {
          *err = job_error;
        }
        return job_ok;
      }
      void Loop() {
        for (;;) {
          const void* sptr = nullptr;
          std::size_t sbytes = 0;
          void* rptr = nullptr;
          std::size_t rbytes = 0;
          {
            std::unique_lock lk(mu);
            cv.wait(lk, [this] { return stop || has_job; });
            if (stop && !has_job) {
              return;
            }
            sptr = send_ptr;
            sbytes = send_bytes;
            rptr = recv_ptr;
            rbytes = recv_bytes;
            has_job = false;
          }
          std::string err;
          const bool ok = comm->TransferBulk(sptr, sbytes, true, rptr, rbytes,
                                             true, stream, &err);
          {
            std::lock_guard lk(mu);
            job_ok = ok;
            job_error = std::move(err);
            done = true;
          }
          cv.notify_all();
        }
      }
    };

    RdmaWorker rdma(communicator, rdma_stream.stream);
    bool in_flight = false;
    void* prev_recv_ptr = nullptr;
    std::vector<detail::RecvSlice> prev_recv_slices;

    auto finish_in_flight = [&](std::string* err) -> bool {
      if (!in_flight) {
        return true;
      }
      in_flight = false;
      if (!rdma.Wait(err)) {
        return false;
      }
      if (prev_recv_ptr != nullptr && !prev_recv_slices.empty()) {
        std::size_t off = 0;
        const auto* base = static_cast<const std::uint8_t*>(prev_recv_ptr);
        for (const detail::RecvSlice& s : prev_recv_slices) {
          if (hipMemcpyAsync(s.dst, base + off, s.bytes,
                             hipMemcpyDeviceToDevice,
                             scatter_stream.stream) != hipSuccess) {
            if (err != nullptr) {
              *err = "TP2 received weight scatter failed";
            }
            return false;
          }
          off += s.bytes;
        }
        if (hipStreamSynchronize(scatter_stream.stream) != hipSuccess) {
          if (err != nullptr) {
            *err = "TP2 received weight scatter sync failed";
          }
          return false;
        }
      }
      prev_recv_slices.clear();
      return true;
    };

    bool coop_ok = true;
    for (std::size_t k = 0; k < steps; ++k) {
      std::size_t send_bytes = 0;
      void* send_ptr =
          k < my_units.size()
              ? send_bufs[send_bufs[1].ptr != nullptr ? (k % 2) : 0].ptr
              : nullptr;
      if (k < my_units.size()) {
        up.role = detail::UploadRole::kReadAndStage;
        up.peer_stage = static_cast<std::uint8_t*>(send_ptr);
        up.peer_offset = 0;
        up.recv_slices = nullptr;
        run_unit(my_units[k]);
        send_bytes = up.peer_offset;
        if (!up.ok || !stager->Finish(error_msg)) {
          coop_ok = false;
        }
      }
      std::size_t recv_bytes = 0;
      std::vector<detail::RecvSlice> recv_slices;
      if (coop_ok && k < peer_units.size()) {
        up.role = detail::UploadRole::kAllocOnly;
        up.peer_stage = nullptr;
        up.peer_offset = 0;
        up.recv_slices = &recv_slices;
        run_unit(peer_units[k]);
        recv_bytes = up.peer_offset;
        if (!up.ok) {
          coop_ok = false;
        }
      }
      if (!finish_in_flight(error_msg) || !coop_ok) {
        if (!up.ok || !coop_ok) {
          (void)stager->Finish(nullptr);
        }
        coop_ok = false;
        break;
      }
      void* recv_ptr =
          k < peer_units.size()
              ? recv_bufs[recv_bufs[1].ptr != nullptr ? (k % 2) : 0].ptr
              : nullptr;
      prev_recv_ptr = recv_ptr;
      prev_recv_slices = std::move(recv_slices);
      rdma.Submit(send_ptr, send_bytes, recv_ptr, recv_bytes);
      in_flight = true;
    }
    if (coop_ok && !finish_in_flight(error_msg)) {
      coop_ok = false;
    }
    if (source != nullptr) {
      source->UploadDone(false);
    }
    if (!coop_ok) {
      return nullptr;
    }
    const auto load_end = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(load_end - load_start)
            .count();
    const double r0_mbps = partition->rank == 0 ? local_mbps : peer_mbps;
    const double r1_mbps = partition->rank == 0 ? peer_mbps : local_mbps;
    std::ostringstream info;
    info << std::fixed << std::setprecision(1) << "event=tp_weight_load mode="
         << (split_layer == num_layers ? "rank0_reads"
             : split_layer == 0        ? "rank1_reads"
                                       : "split")
         << " split_layer=" << split_layer << "/" << num_layers
         << " top_owner=" << top_owner << " r0_probe_mbps=" << r0_mbps
         << " r1_probe_mbps=" << r1_mbps << " elapsed_ms=" << load_ms;
    m->tp_load_info_ = info.str();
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
    m->bytes_ -= c.source_bytes + detail::kTailMargin;
  }
  return m;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
