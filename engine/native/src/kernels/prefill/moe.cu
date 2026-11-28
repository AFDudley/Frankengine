// Prefill MoE routing (model._moe / _moe_grouped for T tokens): router selection, expert-sorted pair lists and
// tiles, and the deterministic combine. The grouped expert GEMMs are in wgemm.cu.
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace ingine::kernels::prefill {
namespace {

// Warp per token: sigmoid scores, 8 rounds of arg-max over s + bias (lowest expert on ties).
__global__ void topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                            int* __restrict__ idx, float* __restrict__ wts, int* __restrict__ counts) {
  const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  float sc[4], key[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane + 32 * i;
    sc[i] = 1.f / (1.f + expf(-logits[size_t(t) * kExperts + e]));
    key[i] = sc[i] + bias[e];
  }
  int sel_e[kTopK];
  float sel_s[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float best = -INFINITY;
    int be = kExperts;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (key[i] > best) best = key[i], be = lane + 32 * i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ob > best || (ob == best && oe < be)) best = ob, be = oe;
    }
    sel_e[k] = be;
    float s_be = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (lane + 32 * i == be) s_be = sc[i], key[i] = -INFINITY;
    sel_s[k] = __shfl_sync(0xffffffffu, s_be, be & 31);
  }
  if (lane == 0) {
    float sum = sel_s[0];
#pragma unroll
    for (int k = 1; k < kTopK; ++k) sum += sel_s[k];
    const float den = sum + 1e-20f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      idx[size_t(t) * kTopK + k] = sel_e[k];
      wts[size_t(t) * kTopK + k] = sel_s[k] / den * 8.f;
      atomicAdd(counts + sel_e[k], 1);
    }
  }
}

// Both GEMMs consume the same expert-sorted tiles.
__global__ void route_layout_kernel(const int* idx, int T, int TR, MoeWork w) {
  __shared__ int offsets[kExperts], first_tile[kExperts];
  const int e = threadIdx.x;
  if (e == 0) {
    int rows = 0, tiles = 0;
    for (int i = 0; i < kExperts; ++i) {
      offsets[i] = rows;
      first_tile[i] = tiles;
      rows += w.counts[i];
      tiles += (w.counts[i] + TR - 1) / TR;
    }
    *w.tiles_n = tiles;
  }
  __syncthreads();
  const int base = offsets[e];
  const int count = w.counts[e];
  for (int r = 0; r < count; r += TR)
    w.tiles[first_tile[e] + r / TR] = make_int4(e, base + r, min(TR, count - r), 0);
  if (w.cursors) {
    w.cursors[e] = base;
  } else {
    // Standalone callers with only the original five routing buffers.
    __syncthreads();
    for (int p = e; p < T * kTopK; p += kExperts) {
      const int pos = atomicAdd(offsets + idx[p], 1);
      w.pair_token[pos] = p / kTopK;
      w.pair_dst[pos] = p;
    }
  }
}

__global__ void route_scatter_kernel(const int* idx, int T, MoeWork w) {
  constexpr int items = 4;
  __shared__ int bins[kExperts];
  const int tid = threadIdx.x;
  if (tid < kExperts) bins[tid] = 0;
  __syncthreads();
  int experts[items], ranks[items];
  const int size = T * kTopK;
  const int begin = blockIdx.x * blockDim.x * items + tid;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int p = begin + i * blockDim.x;
    if (p < size) {
      experts[i] = idx[p];
      ranks[i] = atomicAdd(&bins[experts[i]], 1);
    }
  }
  __syncthreads();
  if (tid < kExperts && bins[tid]) bins[tid] = atomicAdd(w.cursors + tid, bins[tid]);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int p = begin + i * blockDim.x;
    if (p < size) {
      const int pos = bins[experts[i]] + ranks[i];
      w.pair_token[pos] = p / kTopK;
      w.pair_dst[pos] = p;
    }
  }
}

// out[t] = bf16(sum_slot down[t, slot] * wts[t, slot]), 4 channels per thread.
__global__ void __launch_bounds__(kHidden / 4) combine_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                                                            uint2* __restrict__ out) {
  const int t = blockIdx.x, c = threadIdx.x;
  float acc[4];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const uint2 d = down[(size_t(t) * kTopK + k) * (kHidden / 4) + c];
    const float wk = wts[size_t(t) * kTopK + k];
    const float p[4] = {__fmul_rn(bf_lo(d.x), wk), __fmul_rn(bf_hi(d.x), wk), __fmul_rn(bf_lo(d.y), wk),
                        __fmul_rn(bf_hi(d.y), wk)};
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]);
  }
  out[size_t(t) * (kHidden / 4) + c] = make_uint2(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]));
}

template <bool BF16>
__global__ void __launch_bounds__(kHidden / 4) combine_partial_kernel(const float4* down, const float* wts,
                                                                      float4* fp32, uint2* bf16) {
  const int t = blockIdx.x, c = threadIdx.x;
  float4 acc{};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const float4 d = down[(size_t(t) * kTopK + k) * (kHidden / 4) + c];
    const float w = wts[size_t(t) * kTopK + k];
    acc.x = __fadd_rn(acc.x, __fmul_rn(d.x, w));
    acc.y = __fadd_rn(acc.y, __fmul_rn(d.y, w));
    acc.z = __fadd_rn(acc.z, __fmul_rn(d.z, w));
    acc.w = __fadd_rn(acc.w, __fmul_rn(d.w, w));
  }
  const size_t i = size_t(t) * (kHidden / 4) + c;
  if constexpr (BF16) bf16[i] = make_uint2(pack_bf16x2(acc.x, acc.y), pack_bf16x2(acc.z, acc.w));
  else fp32[i] = acc;
}

}  // namespace

int moe_tile_rows(int T) {
  static const int forced = [] {
    const char* e = std::getenv("INGINE_MOE_TILE_ROWS");
    const int v = e ? std::atoi(e) : 0;
    return v == 32 || v == 128 || v == 256 ? v : 0;
  }();
  static const bool bf16 = [] {
    const char* e = std::getenv("INGINE_PREFILL_MMA");
    return e && std::string(e) == "bf16";
  }();
  if (forced) return forced;
  if (bf16) return T <= 512 ? 32 : 128;
  // Keep TR=128 default (TM=128xTN=128 beats TM=256xTN=64 by +10-13% on GB10 across T=2K..8K); TR=256 stays opt-in.
  return 128;
}

// The maximum can occur immediately before either change in default tile height.
int moe_tiles_capacity(int max_T) {
  return std::max({moe_max_tiles(std::min(max_T, 512)), moe_max_tiles(std::min(max_T, 2047)), moe_max_tiles(max_T)});
}

void moe_topk(const float* logits, const float* bias, int T, int* idx, float* wts, int* counts, cudaStream_t stream) {
  topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(logits, bias, T, idx, wts, counts);
}

void moe_route(const int* idx, int T, const MoeWork& w, cudaStream_t stream) {
  route_layout_kernel<<<1, kExperts, 0, stream>>>(idx, T, moe_tile_rows(T), w);
  constexpr int block = 256, chunk = 4 * block;
  if (w.cursors)
    route_scatter_kernel<<<(T * kTopK + chunk - 1) / chunk, block, 0, stream>>>(idx, T, w);
}

void moe_combine(const __nv_bfloat16* down, const float* wts, int T, __nv_bfloat16* out, cudaStream_t stream) {
  combine_kernel<<<T, kHidden / 4, 0, stream>>>(reinterpret_cast<const uint2*>(down), wts,
                                                reinterpret_cast<uint2*>(out));
}

void moe_combine_partial(const float* down, const float* wts, int T, float* fp32, __nv_bfloat16* bf16,
                          cudaStream_t stream) {
  const auto* input = reinterpret_cast<const float4*>(down);
  if (bf16) combine_partial_kernel<true><<<T, kHidden / 4, 0, stream>>>(input, wts, nullptr, reinterpret_cast<uint2*>(bf16));
  else combine_partial_kernel<false><<<T, kHidden / 4, 0, stream>>>(input, wts, reinterpret_cast<float4*>(fp32), nullptr);
}

}  // namespace ingine::kernels::prefill
