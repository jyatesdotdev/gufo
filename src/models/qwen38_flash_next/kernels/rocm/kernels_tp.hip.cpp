#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kThreads = 256;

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

}  // namespace gufo::models::qwen38_flash_next::rocm
