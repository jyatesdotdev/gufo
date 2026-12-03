#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_DETAIL_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_DETAIL_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/weight_source.hpp"

namespace gufo::models::qwen38_flash_next::rocm::detail {

namespace flash_next = ext::qwen::flash_next;

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
inline constexpr std::size_t kTailMargin = 4096;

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
                    std::string* why);

enum class UploadRole {
  kLocalOnly,
  kReadAndStage,
  kAllocOnly,
};

struct RecvSlice {
  void* dst{nullptr};
  std::size_t bytes{0};
};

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
  UploadRole role{UploadRole::kLocalOnly};
  std::uint8_t* peer_stage{nullptr};
  std::size_t peer_offset{0};
  std::vector<RecvSlice>* recv_slices{nullptr};

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  void* StagePeer(std::size_t size) {
    if (size == 0) {
      return nullptr;
    }
    void* p = peer_stage != nullptr ? peer_stage + peer_offset : nullptr;
    peer_offset += size;
    return p;
  }

  void RecordRecv(void* dst, std::size_t size) {
    if (size == 0) {
      return;
    }
    if (!Measuring() && recv_slices != nullptr) {
      recv_slices->push_back({dst, size});
    }
    peer_offset += size;
  }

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

  /// A contiguous range of a matrix's rows, or of a vector's elements.
  struct Span {
    const TensorRef* t;
    std::uint64_t begin;
    std::uint64_t count;
  };

  [[nodiscard]] bool Source(const TensorRef& t, std::size_t size, void* device,
                            std::uint64_t relative_offset = 0);
  DeviceTensor CopyFormat(const TensorRef& t,
                          const flash_next::UploadHint& hint);
  bool RejectFormat(const TensorRef& t);
  void FailAllocation(std::string_view name, std::size_t size);
  void Fail(const std::string& message);
  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size);
  DeviceTensor Projection(const TensorRef& t,
                          const flash_next::UploadHint& hint = {});
  DeviceTensor CopyRange(const TensorRef& t, std::uint64_t relative_offset,
                         std::size_t size, std::uint32_t experts);
  DeviceTensor Copy(const TensorRef& t);

  // Tensor-parallel weight sharding helpers (device_model_tp.cpp).
  static std::size_t SpanBytes(core::GgmlType type, std::size_t elements);
  DeviceTensor CopyExpertRows(const TensorRef& t);
  DeviceTensor CopyExpertColumns(const TensorRef& t);
  DeviceTensor CopySplitRows(const TensorRef& t, std::uint32_t begin,
                             std::uint32_t peer_begin, std::uint32_t count);
  DeviceTensor CopySplitColumns(const TensorRef& t, std::uint32_t begin,
                                std::uint32_t peer_begin, std::uint32_t count);
  DeviceTensor GatherColumns(
      const TensorRef& t,
      const std::vector<std::pair<std::uint32_t, std::uint32_t>>& ranges,
      const std::vector<std::pair<std::uint32_t, std::uint32_t>>& peer_ranges =
          {});
  DeviceTensor GatherRows(const std::vector<Span>& spans,
                          const std::vector<Span>& peer_spans, bool narrow);
  DeviceTensor GatherElements(const std::vector<Span>& spans,
                              const std::vector<Span>& peer_spans);
  void SplitLinear(const LayerWeights& l, DeviceLayer& d);
  void SplitAttention(const LayerWeights& l, DeviceLayer& d);
  bool SplitSharedExpert(const LayerWeights& l, DeviceLayer& d);

  DeviceTensor CopyF32(const TensorRef& t);
  DeviceTensor UploadWidened(const TensorRef& t);
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden);
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false);
  DeviceMixer Mixer(const HcMixer& m);
  DeviceLayer Layer(const LayerWeights& l, const MixerHeads& heads, bool split);
  void UploadTop(const ModelWeights& w, Uploaded& u);
  void UploadLayer(const ModelWeights& w, std::uint32_t index,
                   const MixerHeads& heads, bool split, Uploaded& u);
  void UploadMtp(const ModelWeights& w, const MtpWeights& mtp,
                 std::uint32_t trunk_shards, Uploaded& u);
  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards, const MixerHeads& heads,
                 bool split);
};

}  // namespace gufo::models::qwen38_flash_next::rocm::detail

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_DETAIL_HPP_
