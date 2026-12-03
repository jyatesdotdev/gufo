#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kThreads = 256;
constexpr std::uint32_t kInvalidPackedId = (1u << 24) - 1u;

__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

// Every thread's copies reach the system scope before its block is counted;
// the last block to finish publishes `value`, so the host that reads it also
// sees the whole partial.
__global__ void StagePartialKernel(const float* __restrict__ partial,
                                   float* __restrict__ send, std::size_t count,
                                   std::uint32_t* arrivals,
                                   std::uint64_t* ready, std::uint64_t value) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vectors = count / 4;
  for (std::size_t i = first; i < vectors; i += stride) {
    reinterpret_cast<float4*>(send)[i] =
        reinterpret_cast<const float4*>(partial)[i];
  }
  for (std::size_t i = vectors * 4 + first; i < count; i += stride) {
    send[i] = partial[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) +
                                  1 ==
                              gridDim.x) {
    __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

__global__ void WaitValueKernel(const std::uint64_t* flag, std::uint64_t value,
                                std::uint64_t ticks, std::uint32_t* timed_out) {
  const std::uint64_t start = wall_clock64();
  while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) <
         value) {
    if (wall_clock64() - start > ticks) {
      __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void SplitArgmaxPartialKernel(const float* logits,
                                         ArgmaxCandidate* partial,
                                         std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const float* src = logits;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = best;
  }
}

__global__ void SplitArgmaxPartKernel(const float* logits,
                                      const ArgmaxCandidate* partial,
                                      float* exchange, std::uint32_t width,
                                      std::uint32_t first, std::uint32_t part) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  for (std::uint32_t i = threadIdx.x; i < width; i += kThreads) {
    exchange[i] = 0.0F;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (part == 0 && isnan(logits[0])) {
      best = {INFINITY, 0};
    } else if (best.index != INT32_MAX) {
      best.index += static_cast<std::int32_t>(first);
    } else {
      best.index = (1 << 24) - 1;  // No candidate; above every vocab index.
    }
    // Vocabulary indices are below 2^24, so the float carries them exactly.
    exchange[2 * part] = best.value;
    exchange[2 * part + 1] = static_cast<float>(best.index);
  }
}

__global__ void SplitArgmaxFinishKernel(const float* exchange,
                                        std::int32_t* out) {
  const ArgmaxCandidate a{exchange[0], static_cast<std::int32_t>(exchange[1])};
  const ArgmaxCandidate b{exchange[2], static_cast<std::int32_t>(exchange[3])};
  out[0] = BetterCandidate(a, b).index;
}

__global__ void SplitArgmaxBatchPartialKernel(const float* logits,
                                              std::uint32_t stride,
                                              ArgmaxCandidate* partial,
                                              std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t row = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(row) * stride;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[row * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void SplitArgmaxBatchPartKernel(
    const float* logits, std::uint32_t stride, const ArgmaxCandidate* partial,
    float* exchange, std::uint32_t width, std::uint32_t rows,
    std::uint32_t row_offset, std::uint32_t total_rows, std::uint32_t count,
    std::uint32_t first, std::uint32_t part, bool zero_exchange,
    const std::int32_t* remap_table, std::uint32_t remap_threshold,
    std::uint32_t remap_count) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  if (zero_exchange) {
    for (std::uint32_t i = threadIdx.x; i < width; i += kThreads) {
      exchange[i] = 0.0F;
    }
    __syncthreads();
  }
  for (std::uint32_t r = 0; r < rows; ++r) {
    ArgmaxCandidate best{-INFINITY, INT32_MAX};
    if (threadIdx.x < kArgmaxParts) {
      best = partial[r * kArgmaxParts + threadIdx.x];
    }
    best = ArgmaxBlock(best, shared);
    if (threadIdx.x == 0) {
      const float* row_logits = logits + static_cast<std::size_t>(r) * stride;
      if (part == 0 && count > 0 && isnan(row_logits[0])) {
        best = {INFINITY, 0};
      } else if (best.index != INT32_MAX) {
        const auto raw = static_cast<std::uint32_t>(best.index);
        if (remap_table != nullptr && raw >= remap_threshold &&
            raw < remap_threshold + remap_count) {
          const std::int32_t mapped = remap_table[raw - remap_threshold];
          if (mapped >= 0) {
            best.index = mapped;
          } else {
            best = {-INFINITY, static_cast<std::int32_t>(kInvalidPackedId)};
          }
        } else {
          best.index = static_cast<std::int32_t>(raw + first);
        }
      } else {
        best.index = static_cast<std::int32_t>(kInvalidPackedId);
      }
      const std::uint32_t slot = part * total_rows + row_offset + r;
      exchange[2 * slot] = best.value;
      exchange[2 * slot + 1] = static_cast<float>(best.index);
    }
    __syncthreads();
  }
}

__global__ void SplitArgmaxBatchFinishIdsKernel(const float* exchange,
                                                std::int32_t* out,
                                                std::uint32_t rows) {
  const std::uint32_t r = threadIdx.x;
  if (r >= rows) {
    return;
  }
  const ArgmaxCandidate a{exchange[2 * r],
                          static_cast<std::int32_t>(exchange[2 * r + 1])};
  const ArgmaxCandidate b{
      exchange[2 * (rows + r)],
      static_cast<std::int32_t>(exchange[2 * (rows + r) + 1])};
  out[r] = BetterCandidate(a, b).index;
}

__device__ __forceinline__ float CleanCandidateScore(float value) {
  return isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
}

__device__ __forceinline__ bool BetterCandidateSlot(float va, std::uint32_t ida,
                                                    unsigned idx_a, float vb,
                                                    std::uint32_t idb,
                                                    unsigned idx_b) {
  const float ca = CleanCandidateScore(va);
  const float cb = CleanCandidateScore(vb);
  if (ca != cb) {
    return ca > cb;
  }
  if (ida != idb) {
    return ida < idb;
  }
  return idx_a < idx_b;
}

__global__ void SplitMtpCandidatesPackKernel(
    const std::uint32_t* ids, const float* scores, float* exchange,
    std::uint32_t width, std::uint32_t row, std::uint32_t total_rows,
    std::uint32_t local_count, std::uint32_t slot_width, std::uint32_t first,
    std::uint32_t part, bool zero_exchange) {
  if (zero_exchange) {
    for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
      exchange[i] = 0.0F;
    }
    __syncthreads();
  }
  const std::uint32_t k = threadIdx.x;
  if (k >= slot_width) {
    return;
  }
  const std::uint32_t raw_id =
      (ids != nullptr && k < local_count) ? ids[k] : UINT32_MAX;
  const bool valid = raw_id != UINT32_MAX;
  float score = valid && scores != nullptr ? scores[k] : -INFINITY;
  if (!isfinite(score)) {
    score = -INFINITY;
  }
  const std::uint32_t global_id = valid ? (raw_id + first) : kInvalidPackedId;
  const std::size_t base =
      (static_cast<std::size_t>(part) * total_rows + row) * (2 * slot_width) +
      2 * k;
  exchange[base] = score;
  exchange[base + 1] = static_cast<float>(global_id);
}

__global__ void SplitMtpCandidatesMergeKernel(
    const float* exchange, std::uint32_t* out_ids, float* out_scores,
    std::uint32_t row, std::uint32_t total_rows, std::uint32_t slot_width,
    std::uint32_t out_count) {
  __shared__ float s_val[128];
  __shared__ std::uint32_t s_id[128];
  const unsigned tid = threadIdx.x;
  const unsigned total = 2 * slot_width;
  if (tid < total) {
    const unsigned p = tid < slot_width ? 0u : 1u;
    const unsigned k = tid < slot_width ? tid : tid - slot_width;
    const std::size_t base =
        (static_cast<std::size_t>(p) * total_rows + row) * (2 * slot_width) +
        2 * k;
    s_val[tid] = exchange[base];
    const auto id = static_cast<std::uint32_t>(exchange[base + 1]);
    s_id[tid] = id == kInvalidPackedId ? UINT32_MAX : id;
  }
  __syncthreads();
  if (tid < total) {
    const float my_val = s_val[tid];
    const std::uint32_t my_id = s_id[tid];
    unsigned rank = 0;
    for (unsigned j = 0; j < total; ++j) {
      if (j != tid &&
          BetterCandidateSlot(s_val[j], s_id[j], j, my_val, my_id, tid)) {
        ++rank;
      }
    }
    if (rank < out_count) {
      out_ids[rank] = my_id;
      out_scores[rank] = isfinite(my_val) ? my_val : -INFINITY;
    }
  }
}

__global__ void AssembleSplitLogitsVec4Kernel(const float4* __restrict__ left,
                                              const float4* __restrict__ right,
                                              float4* __restrict__ dst,
                                              std::uint32_t rows,
                                              std::uint32_t half4) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half4) {
    return;
  }
  const std::uint32_t r = blockIdx.y;
  if (r >= rows) {
    return;
  }
  const std::size_t src_off = static_cast<std::size_t>(r) * half4 + i;
  const std::size_t dst_off = static_cast<std::size_t>(r) * 2 * half4 + i;
  dst[dst_off] = left[src_off];
  dst[dst_off + half4] = right[src_off];
}

__global__ void AssembleSplitLogitsKernel(const float* __restrict__ left,
                                          const float* __restrict__ right,
                                          float* __restrict__ dst,
                                          std::uint32_t rows,
                                          std::uint32_t half) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) {
    return;
  }
  const std::uint32_t r = blockIdx.y;
  if (r >= rows) {
    return;
  }
  const std::size_t src_off = static_cast<std::size_t>(r) * half + i;
  const std::size_t dst_off = static_cast<std::size_t>(r) * 2 * half + i;
  dst[dst_off] = left[src_off];
  dst[dst_off + half] = right[src_off];
}

}  // namespace

void StagePartial(const float* partial, float* send, std::size_t count,
                  std::uint32_t* arrivals, std::uint64_t* ready,
                  std::uint64_t value, hipStream_t stream) {
  const std::size_t threads = std::max<std::size_t>(1, count / 4);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(StagePartialKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, partial, send, count, arrivals, ready, value);
}

void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream) {
  hipLaunchKernelGGL(WaitValueKernel, dim3(1), dim3(1), 0, stream, flag, value,
                     ticks, timed_out);
}

void AssembleSplitLogits(const float* local, const float* peer, float* dst,
                         std::uint32_t rows, std::uint32_t half,
                         std::uint32_t rank, hipStream_t stream) {
  if (rows == 0 || half == 0) {
    return;
  }
  const float* left = rank == 0 ? local : peer;
  const float* right = rank == 0 ? peer : local;
  if (half % 4 == 0) {
    const std::uint32_t half4 = half / 4;
    const unsigned blocks = (half4 + kThreads - 1) / kThreads;
    hipLaunchKernelGGL(AssembleSplitLogitsVec4Kernel, dim3(blocks, rows),
                       dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(left),
                       reinterpret_cast<const float4*>(right),
                       reinterpret_cast<float4*>(dst), rows, half4);
    return;
  }
  const unsigned blocks = (half + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(AssembleSplitLogitsKernel, dim3(blocks, rows),
                     dim3(kThreads), 0, stream, left, right, dst, rows, half);
}

void SplitArgmaxPart(const float* logits, ArgmaxCandidate* scratch,
                     float* exchange, std::uint32_t width, std::uint32_t count,
                     std::uint32_t first, std::uint32_t part,
                     hipStream_t stream) {
  hipLaunchKernelGGL(SplitArgmaxPartialKernel, dim3(kArgmaxParts, 1),
                     dim3(kThreads), 0, stream, logits, scratch, count);
  hipLaunchKernelGGL(SplitArgmaxPartKernel, dim3(1), dim3(kThreads), 0, stream,
                     logits, scratch, exchange, width, first, part);
}

void SplitArgmaxFinish(const float* exchange, std::int32_t* out,
                       hipStream_t stream) {
  hipLaunchKernelGGL(SplitArgmaxFinishKernel, dim3(1), dim3(1), 0, stream,
                     exchange, out);
}

void SplitArgmaxBatchPart(const float* logits, std::uint32_t stride,
                          ArgmaxCandidate* scratch, float* exchange,
                          std::uint32_t width, std::uint32_t rows,
                          std::uint32_t row_offset, std::uint32_t total_rows,
                          std::uint32_t count, std::uint32_t first,
                          std::uint32_t part, bool zero_exchange,
                          hipStream_t stream, const std::int32_t* remap_table,
                          std::uint32_t remap_threshold,
                          std::uint32_t remap_count) {
  hipLaunchKernelGGL(SplitArgmaxBatchPartialKernel, dim3(kArgmaxParts, rows),
                     dim3(kThreads), 0, stream, logits, stride, scratch, count);
  hipLaunchKernelGGL(SplitArgmaxBatchPartKernel, dim3(1), dim3(kThreads), 0,
                     stream, logits, stride, scratch, exchange, width, rows,
                     row_offset, total_rows, count, first, part, zero_exchange,
                     remap_table, remap_threshold, remap_count);
}

void SplitArgmaxBatchFinishIds(const float* exchange, std::int32_t* out,
                               std::uint32_t rows, hipStream_t stream) {
  hipLaunchKernelGGL(SplitArgmaxBatchFinishIdsKernel, dim3(1), dim3(rows), 0,
                     stream, exchange, out, rows);
}

void SplitMtpCandidatesPack(const std::uint32_t* ids, const float* scores,
                            float* exchange, std::uint32_t width,
                            std::uint32_t row, std::uint32_t total_rows,
                            std::uint32_t local_count, std::uint32_t slot_width,
                            std::uint32_t first, std::uint32_t part,
                            bool zero_exchange, hipStream_t stream) {
  const unsigned threads = std::max(kThreads, slot_width);
  hipLaunchKernelGGL(SplitMtpCandidatesPackKernel, dim3(1), dim3(threads), 0,
                     stream, ids, scores, exchange, width, row, total_rows,
                     local_count, slot_width, first, part, zero_exchange);
}

void SplitMtpCandidatesMerge(const float* exchange, std::uint32_t* out_ids,
                             float* out_scores, std::uint32_t row,
                             std::uint32_t total_rows, std::uint32_t slot_width,
                             std::uint32_t out_count, hipStream_t stream) {
  const unsigned threads = 2 * slot_width;
  hipLaunchKernelGGL(SplitMtpCandidatesMergeKernel, dim3(1), dim3(threads), 0,
                     stream, exchange, out_ids, out_scores, row, total_rows,
                     slot_width, out_count);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
