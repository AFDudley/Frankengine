#include "model/dflash2.h"
#include "model/dflash2_env.h"
#include "model/tp_runtime.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/batch/dense.h"
#include "kernels/dense/dense.h"
#include "kernels/draft/dflash2_selector.h"
#include "kernels/draft/gemm.h"
#include "kernels/draft/draft.h"
#include "kernels/draft/shortlist.h"
#include "kernels/head/nvfp4_head.h"

#include <math_constants.h>
#include <mma.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ingine::model {
namespace {
using Bf = __nv_bfloat16;
namespace head = kernels::head;
namespace batch = kernels::batch;
namespace draft = kernels::draft;
constexpr int H = 2304, I = 6912, Q = 4096, KV = 1024, W = 2048;
constexpr int D = 128, QHeads = Q / D, KVHeads = KV / D;
constexpr int Group = 16, Groups = H / Group, Coefficients = 4 * Groups;
constexpr int CommitBatch = 128, Threads = 128, LayerCount = 5;
constexpr int Block = DFlash2::block, Proposals = Block - 1;
static_assert(Block == 8 && Coefficients == 576 && Coefficients % 16 == 0 && (KV / 2) % 16 == 0);
constexpr int Rank = 256, Vocabulary = 201024, AttentionTile = 128;

__host__ __device__ constexpr bool short_attention(int position) {
  return position + Block <= AttentionTile;
}

bool enabled_by_default(const char* name) {
  const char* value = std::getenv(name);
  return !value || std::string_view(value) != "0";
}

bool batch_head_requested() {
  const char* value = std::getenv("INGINE_DFLASH2_FUSED_HEAD");
  return value && std::string_view(value) == "1";
}

bool small_head_enabled() {
  const char* value = std::getenv("INGINE_DFLASH2_GEMV_TOPK");
  // Opt-in (=1): uses 62 regs vs 44 on Split=6 GEMV (+61 us on 48-SM GB10); keep for high-SM GPU A/B.
  return !std::getenv("INKLING_DFLASH2_DUMP") && !batch_head_requested() &&
         value && std::string_view(value) == "1";
}

__device__ __forceinline__ void normalize_row(const Bf* x, const Bf* weight, int width, int position,
                                               Bf* out, float* sums) {
  const int lane = threadIdx.x;
  float sum = 0;
  for (int i = lane; i < width; i += Threads) {
    const float value = __bfloat162float(x[i]);
    sum += value * value;
  }
  sums[lane] = sum;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / width + 1e-6f);
  if (position < 0) {
    for (int i = lane; i < width; i += Threads)
      out[i] = __float2bfloat16(__bfloat162float(x[i]) * scale * __bfloat162float(weight[i]));
  } else {
    const int other = (lane + D / 2) % D;
    const float value = __bfloat162float(__float2bfloat16(__bfloat162float(x[lane]) * scale *
                                                        __bfloat162float(weight[lane])));
    const float pair = __bfloat162float(__float2bfloat16(__bfloat162float(x[other]) * scale *
                                                       __bfloat162float(weight[other])));
    float sine, cosine;
    sincosf(position * powf(10000.f, -2.f * (lane % (D / 2)) / D), &sine, &cosine);
    out[lane] = __float2bfloat16(value * cosine + (lane < D / 2 ? -pair : pair) * sine);
  }
}

__global__ void normalize(const Bf* x, const Bf* weight, int width, int heads,
                          int position, Bf* out, int ring, const int* device_position = nullptr) {
  __shared__ float sums[Threads];
  if (device_position) position = *device_position;
  const int row = blockIdx.x / heads;
  const int head_idx = blockIdx.x % heads;
  const int slot = ring ? (position + row) % ring : row;
  normalize_row(x + blockIdx.x * width, weight, width, position < 0 ? position : position + row,
                out + (slot * heads + head_idx) * width, sums);
}

using Bf2 = __nv_bfloat162;
constexpr int Warp = 32, Warps = Threads / Warp, VectorWidth = 8;
static_assert(Warps == 4 && H % VectorWidth == 0 && (I / 2) % VectorWidth == 0);

__device__ __forceinline__ Bf2 bf16_pair(unsigned bits) {
  return __nv_bfloat162_raw{static_cast<unsigned short>(bits),
                          static_cast<unsigned short>(bits >> 16)};
}

__device__ __forceinline__ unsigned pair_bits(Bf2 pair) {
  const __nv_bfloat162_raw raw = pair;
  return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
  for (int offset = Warp / 2; offset; offset /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  return sum;
}

__device__ __forceinline__ float hidden_rms_scale(float sum, float* warp_sums) {
  const int lane = threadIdx.x % Warp;
  sum = warp_sum(sum);
  if (!lane) warp_sums[threadIdx.x / Warp] = sum;
  __syncthreads();
  sum = (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
  return rsqrtf(sum / H + 1e-6f);
}

__device__ __forceinline__ float add_squares(float sum, unsigned bits) {
  const float2 x = __bfloat1622float2(bf16_pair(bits));
  return (sum + x.x * x.x) + x.y * x.y;
}

__device__ __forceinline__ Bf2 normalize_pair(float2 x, Bf2 weight, float scale) {
  const float2 w = __bfloat1622float2(weight);
  return __floats2bfloat162_rn(x.x * scale * w.x, x.y * scale * w.y);
}

__device__ __forceinline__ unsigned normalize_pair_bits(unsigned x, unsigned weight, float scale) {
  return pair_bits(normalize_pair(__bfloat1622float2(bf16_pair(x)), bf16_pair(weight), scale));
}

// 10000^(-2i/D), rounded to FP32. Each lane reads the frequencies for a pair.
__device__ constexpr float RopeInvFreq[D / 2] = {
  1.00000000f, 0.865964353f, 0.749894202f, 0.649381638f, 0.562341332f, 0.486967534f, 0.421696514f, 0.365174115f,
  0.316227764f, 0.273841977f, 0.237137377f, 0.205352500f, 0.177827939f, 0.153992653f, 0.133352146f, 0.115478195f,
  0.100000001f, 0.0865964293f, 0.0749894232f, 0.0649381652f, 0.0562341325f, 0.0486967526f, 0.0421696492f, 0.0365174115f,
  0.0316227749f, 0.0273841955f, 0.0237137377f, 0.0205352511f, 0.0177827943f, 0.0153992651f, 0.0133352140f, 0.0115478197f,
  0.00999999978f, 0.00865964312f, 0.00749894232f, 0.00649381615f, 0.00562341325f, 0.00486967526f, 0.00421696482f, 0.00365174119f,
  0.00316227763f, 0.00273841969f, 0.00237137382f, 0.00205352507f, 0.00177827943f, 0.00153992651f, 0.00133352145f, 0.00115478202f,
  0.00100000005f, 0.000865964335f, 0.000749894185f, 0.000649381604f, 0.000562341302f, 0.000486967532f, 0.000421696517f, 0.000365174114f,
  0.000316227757f, 0.000273841957f, 0.000237137370f, 0.000205352510f, 0.000177827940f, 0.000153992660f, 0.000133352150f, 0.000115478200f,
};

__device__ __forceinline__ void normalize_head_row(const Bf* x, const Bf* weight, int position, Bf* out) {
  constexpr int Half = D / 4;  // number of BF16 pairs in each rotary half
  const int lane = threadIdx.x;
  const auto* src = reinterpret_cast<const Bf2*>(x);
  const auto* w = reinterpret_cast<const Bf2*>(weight);
  auto* dst = reinterpret_cast<Bf2*>(out);
  const float2 a = __bfloat1622float2(src[lane]);
  const float2 b = __bfloat1622float2(src[lane + Half]);
  // Target the same reduction tree as normalize_row: stride 64 first,
  // then reduce even and odd channels independently before adding them.
  const float even = __fadd_rn(__fmul_rn(a.x, a.x), __fmul_rn(b.x, b.x));
  const float odd = __fadd_rn(__fmul_rn(a.y, a.y), __fmul_rn(b.y, b.y));
  const float scale = rsqrtf((warp_sum(even) + warp_sum(odd)) / D + 1e-6f);
  const Bf2 norm_a = normalize_pair(a, w[lane], scale);
  const Bf2 norm_b = normalize_pair(b, w[lane + Half], scale);
  if (position < 0) {
    dst[lane] = norm_a;
    dst[lane + Half] = norm_b;
    return;
  }
  // Round both normalized halves to BF16 before rotating, as in normalize_row.
  const float2 u = __bfloat1622float2(norm_a), v = __bfloat1622float2(norm_b);
  float s0, c0, s1, c1;
  sincosf(position * RopeInvFreq[2 * lane], &s0, &c0);
  sincosf(position * RopeInvFreq[2 * lane + 1], &s1, &c1);
  dst[lane] = __floats2bfloat162_rn(u.x * c0 + (-v.x) * s0, u.y * c1 + (-v.y) * s1);
  dst[lane + Half] = __floats2bfloat162_rn(v.x * c0 + u.x * s0, v.y * c1 + u.y * s1);
}

__global__ void normalize_head(const Bf* x, const Bf* weight, int heads, int position,
                               Bf* out, int ring, const int* device_position) {
  if (device_position) position = *device_position;
  const int row = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  const int slot = ring ? (position + row) % ring : row;
  normalize_head_row(x + blockIdx.x * D, weight, position < 0 ? position : position + row,
                     out + (slot * heads + head) * D);
}

// Copy the selected verify taps to a fixed input and zero the uncommitted
// rows for the block-wide FP8 projection.
__global__ void stage_commit(draft::RoundInputs round, Bf* taps, int start, int* position) {
  const int count = *round.accepted + 1;
  const int m = *round.m;
  const int row = blockIdx.x;
  int index = 0;
  while (index < round.nwidths && round.widths[index] != m) ++index;
  if (index == round.nwidths) return;
  const auto* src = reinterpret_cast<const uint4*>(round.taps[index]);
  auto* dst = reinterpret_cast<uint4*>(taps);
  constexpr int Vectors = 4 * H / 8;
  for (int i = threadIdx.x; i < Vectors; i += blockDim.x)
    dst[row * Vectors + i] = row < count ? src[row * Vectors + i] : make_uint4(0, 0, 0, 0);
  if (row == 0 && threadIdx.x == 0) *position = start;
}

__global__ void select_commit_count(const int* accepted, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, *accepted);
}

struct CommitRing {
  Bf* keys;
  Bf* values;
  const Bf* knorm;
};

struct CommitRings {
  CommitRing layer[LayerCount];
};

template<bool Fast>
__device__ __forceinline__ void store_commit_head(const Bf* key, const Bf* value, CommitRing ring,
                                                  int destination, int pos, Bf* undo_keys,
                                                  Bf* undo_values, int undo_offset) {
  Bf* key_slot = ring.keys + destination;
  Bf* value_slot = ring.values + destination;
  const int lane = threadIdx.x;
  if constexpr (Fast) {
    if (lane < D / VectorWidth) {
      if (pos >= W && undo_keys) {
        reinterpret_cast<uint4*>(undo_keys + undo_offset)[lane] = reinterpret_cast<const uint4*>(key_slot)[lane];
        reinterpret_cast<uint4*>(undo_values + undo_offset)[lane] = reinterpret_cast<const uint4*>(value_slot)[lane];
      }
      reinterpret_cast<uint4*>(value_slot)[lane] = reinterpret_cast<const uint4*>(value)[lane];
    }
    __syncwarp();  // All lanes must finish saving the old key before normalization overwrites it.
    normalize_head_row(key, ring.knorm, pos, key_slot);
  } else {
    if (pos >= W && undo_keys) {
      undo_keys[undo_offset + lane] = key_slot[lane];
      undo_values[undo_offset + lane] = value_slot[lane];
    }
    value_slot[lane] = value[lane];
    __shared__ float sums[Threads];
    normalize_row(key, ring.knorm, D, pos, key_slot, sums);
  }
}

template<bool Fast>
__global__ void store_commit(const Bf* keys, const Bf* values, CommitRing ring, int kv_heads,
                             const int* position, const int* accepted, Bf* undo_keys, Bf* undo_values) {
  const int row = blockIdx.x / kv_heads, head = blockIdx.x % kv_heads;
  if (row > *accepted) return;
  const int pos = *position + row;
  const int source = (row * kv_heads + head) * D;
  store_commit_head<Fast>(keys + source, values + source, ring, (pos % W * kv_heads + head) * D,
                          pos, undo_keys, undo_values, source);
}

template<bool Fast>
__global__ void store_commit_all_fast(const Bf* kv, const __grid_constant__ CommitRings rings,
                                      int heads, int start,
                                      const int* device_start, const int* accepted, Bf* undo) {
  const int row = blockIdx.x / heads, head = blockIdx.x % heads, layer = blockIdx.y;
  if (accepted && row > *accepted) return;
  const int pos = (device_start ? *device_start : start) + row;
  const int width = heads * D;
  const Bf* key = kv + (row * LayerCount + layer) * 2 * width + head * D;
  Bf* old_keys = undo ? undo + layer * 2 * Block * width : nullptr;
  store_commit_head<Fast>(key, key + width, rings.layer[layer], (pos % W * heads + head) * D, pos,
                          old_keys, old_keys ? old_keys + Block * width : nullptr, row * width + head * D);
}

__global__ void undo_commit(Bf* keys, Bf* values, const Bf* undo_keys, const Bf* undo_values,
                            int start, int kv_dim) {
  const int row = blockIdx.x;
  const int pos = start + row;
  if (pos < W) return;
  const int stride = kv_dim / 8, slot = pos % W;
  for (int i = threadIdx.x; i < stride; i += blockDim.x) {
    reinterpret_cast<uint4*>(keys)[slot * stride + i] = reinterpret_cast<const uint4*>(undo_keys)[row * stride + i];
    reinterpret_cast<uint4*>(values)[slot * stride + i] = reinterpret_cast<const uint4*>(undo_values)[row * stride + i];
  }
}

__global__ void normalize_qkv(const Bf* qkv, const Bf* qnorm, const Bf* knorm, int q_heads,
                              int kv_heads, int position, const int* device_position,
                              Bf* q, Bf* k, Bf* v) {
  __shared__ float sums[Threads];
  if (device_position) position = *device_position;
  const int heads = q_heads + 2 * kv_heads;
  const int row = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  const Bf* src = qkv + blockIdx.x * D;
  if (head < q_heads) {
    normalize_row(src, qnorm, D, position + row, q + (row * q_heads + head) * D, sums);
  } else if (head < q_heads + kv_heads) {
    normalize_row(src, knorm, D, position + row, k + (row * kv_heads + head - q_heads) * D, sums);
  } else {
    v[(row * kv_heads + head - q_heads - kv_heads) * D + threadIdx.x] = src[threadIdx.x];
  }
}

__global__ void normalize_qkv_fast(const Bf* qkv, const Bf* qnorm, const Bf* knorm, int q_heads,
                                   int kv_heads, int position, const int* device_position,
                                   Bf* q, Bf* k, Bf* v) {
  if (device_position) position = *device_position;
  const int heads = q_heads + 2 * kv_heads;
  const int row = blockIdx.x / heads, head = blockIdx.x % heads;
  const Bf* src = qkv + blockIdx.x * D;
  if (head < q_heads) {
    normalize_head_row(src, qnorm, position + row, q + (row * q_heads + head) * D);
  } else if (head < q_heads + kv_heads) {
    normalize_head_row(src, knorm, position + row, k + (row * kv_heads + head - q_heads) * D);
  } else if (threadIdx.x < D / VectorWidth) {
    auto* dst = reinterpret_cast<uint4*>(v + (row * kv_heads + head - q_heads - kv_heads) * D);
    dst[threadIdx.x] = reinterpret_cast<const uint4*>(src)[threadIdx.x];
  }
}

__global__ void convolution(const Bf* x, const Bf* coeff, const Bf* base, int part,
                            Bf* out, bool residual) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= H) return;
  coeff += row * Coefficients + part * 2 * Groups + col / Group;
  base += part * 2 * H + col;
  const int index = row * H + col;
  const Bf a = __hadd(base[0], coeff[0]);
  const Bf b = __hadd(base[H], coeff[Groups]);
  const Bf shifted = row ? x[index - H] : __float2bfloat16(0.f);
  const Bf value = __hadd_rn(__hmul_rn(a, x[index]), __hmul_rn(b, shifted));
  out[index] = residual ? __hadd(out[index], value) : value;
}

__device__ __forceinline__ unsigned residual_pair(unsigned x, unsigned current, unsigned shifted,
                                                   unsigned a, unsigned b, Bf2 ca, Bf2 cb) {
  const Bf2 ac = __hadd2(bf16_pair(a), ca), bc = __hadd2(bf16_pair(b), cb);
  const Bf2 update = __hadd2_rn(__hmul2_rn(ac, bf16_pair(current)),
                                 __hmul2_rn(bc, bf16_pair(shifted)));
  return pair_bits(__hadd2(bf16_pair(x), update));
}

template <bool Residual>
__device__ __forceinline__ void normalize_hidden_row(const Bf* x, const Bf* weight, Bf* out,
                                                    float* warp_sums, const Bf* projection = nullptr,
                                                    const Bf* coeff = nullptr, const Bf* base = nullptr,
                                                    Bf* residual_out = nullptr) {
  constexpr int Vectors = H / VectorWidth;
  constexpr int Loads = (Vectors + Threads - 1) / Threads;
  const int tid = threadIdx.x;
  const auto* input = reinterpret_cast<const uint4*>(x);
  const auto* weights = reinterpret_cast<const uint4*>(weight);
  auto* output = reinterpret_cast<uint4*>(out);
  uint4 values[Loads];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    const int col = tid + i * Threads;
    if (col >= Vectors) break;
    uint4 value = input[col];
    if constexpr (Residual) {
      const auto* projected = reinterpret_cast<const uint4*>(projection);
      const uint4 current = projected[col];
      const uint4 shifted = blockIdx.x ? projected[col - Vectors] : make_uint4(0, 0, 0, 0);
      const uint4 a = reinterpret_cast<const uint4*>(base)[col];
      const uint4 b = reinterpret_cast<const uint4*>(base + H)[col];
      const int group = col * VectorWidth / Group;
      const Bf2 ca = __bfloat162bfloat162(coeff[group]);
      const Bf2 cb = __bfloat162bfloat162(coeff[Groups + group]);
      value = make_uint4(residual_pair(value.x, current.x, shifted.x, a.x, b.x, ca, cb),
                          residual_pair(value.y, current.y, shifted.y, a.y, b.y, ca, cb),
                          residual_pair(value.z, current.z, shifted.z, a.z, b.z, ca, cb),
                          residual_pair(value.w, current.w, shifted.w, a.w, b.w, ca, cb));
      reinterpret_cast<uint4*>(residual_out)[col] = value;
    }
    values[i] = value;
    sum = add_squares(sum, value.x);
    sum = add_squares(sum, value.y);
    sum = add_squares(sum, value.z);
    sum = add_squares(sum, value.w);
  }
  const float scale = hidden_rms_scale(sum, warp_sums);
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    const int col = tid + i * Threads;
    if (col >= Vectors) break;
    const uint4 value = values[i], w = weights[col];
    output[col] = make_uint4(normalize_pair_bits(value.x, w.x, scale),
                             normalize_pair_bits(value.y, w.y, scale),
                             normalize_pair_bits(value.z, w.z, scale),
                             normalize_pair_bits(value.w, w.w, scale));
  }
}

__global__ void normalize_hidden(const Bf* x, const Bf* weight, Bf* out) {
  __shared__ float warp_sums[Warps];
  const int offset = blockIdx.x * H;
  normalize_hidden_row<false>(x + offset, weight, out + offset, warp_sums);
}

// For M=8 dense::embed uses 64 threads, four FP32 partials per thread, and
// a BF16 rounding boundary before the draft's own 128-thread RMSNorm.
__global__ void embed_and_pre_norm(const int64_t* ids, const Bf* table, const float* embed_weight,
                                   const Bf* pre_weight, Bf* x, Bf* normed) {
  constexpr int EmbedThreads = 64, Loads = H / (4 * EmbedThreads);
  static_assert(H % (4 * EmbedThreads) == 0 && Threads >= EmbedThreads);
  __shared__ uint4 embedded[H / VectorWidth];
  __shared__ float upper[Warp], inverse, warp_sums[Warps];
  const int tid = threadIdx.x, row = blockIdx.x;
  const auto* input = reinterpret_cast<const uint2*>(table + std::size_t(ids[row]) * H);
  uint2 raw[Loads];
  float sum = 0.f;
  if (tid < EmbedThreads) {
    float4 acc{};
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      raw[i] = input[tid + i * EmbedThreads];
      const float2 a = __bfloat1622float2(bf16_pair(raw[i].x)), b = __bfloat1622float2(bf16_pair(raw[i].y));
      acc.x = __fadd_rn(acc.x, __fmul_rn(a.x, a.x));
      acc.y = __fadd_rn(acc.y, __fmul_rn(a.y, a.y));
      acc.z = __fadd_rn(acc.z, __fmul_rn(b.x, b.x));
      acc.w = __fadd_rn(acc.w, __fmul_rn(b.y, b.y));
    }
    sum = __fadd_rn(__fadd_rn(__fadd_rn(acc.x, acc.y), acc.z), acc.w);
    if (tid >= Warp) upper[tid - Warp] = sum;
  }
  __syncthreads();
  if (tid < Warp) {
    sum = __fadd_rn(sum, upper[tid]);
#pragma unroll
    for (int d = Warp / 2; d; d /= 2) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
    if (!tid) inverse = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / H), 1e-6f));
  }
  __syncthreads();
  if (tid < EmbedThreads) {
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      const int col = tid + i * EmbedThreads;
      const float4 w = reinterpret_cast<const float4*>(embed_weight)[col];
      const float2 a = __bfloat1622float2(bf16_pair(raw[i].x)), b = __bfloat1622float2(bf16_pair(raw[i].y));
      const uint2 value = make_uint2(
          pair_bits(__floats2bfloat162_rn(__fmul_rn(__fmul_rn(a.x, inverse), w.x),
                                          __fmul_rn(__fmul_rn(a.y, inverse), w.y))),
          pair_bits(__floats2bfloat162_rn(__fmul_rn(__fmul_rn(b.x, inverse), w.z),
                                          __fmul_rn(__fmul_rn(b.y, inverse), w.w))));
      reinterpret_cast<uint2*>(x + row * H)[col] = value;
      reinterpret_cast<uint2*>(embedded)[col] = value;
    }
  }
  __syncthreads();
  normalize_hidden_row<false>(reinterpret_cast<const Bf*>(embedded), pre_weight, normed + row * H, warp_sums);
}

__global__ void residual_conv_and_norm(const Bf* projection, const Bf* coeff, const Bf* base,
                                       const Bf* weight, Bf* x, Bf* out) {
  __shared__ float warp_sums[Warps];
  const int row = blockIdx.x;
  const int offset = row * H;
  normalize_hidden_row<true>(x + offset, weight, out + offset, warp_sums, projection + offset,
                            coeff + row * Coefficients + 2 * Groups, base + 2 * H, x + offset);
}

template <bool Fused>
__global__ void swiglu(const Bf* gate, const Bf* up, int width, Bf* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = Fused ? i + i / width * width : i;
  const float x = __bfloat162float(gate[j]);
  out[i] = __hmul(__float2bfloat16(x / (1.f + expf(-x))), up[j]);
}

__device__ __forceinline__ unsigned swiglu_pair(unsigned gate, unsigned up) {
  const float2 x = __bfloat1622float2(bf16_pair(gate));
  const Bf2 silu = __floats2bfloat162_rn(x.x / (1.f + expf(-x.x)), x.y / (1.f + expf(-x.y)));
  return pair_bits(__hmul2(silu, bf16_pair(up)));
}

constexpr int SwigluThreads = 64;

template <bool Fused>
__global__ void swiglu_fast(const Bf* gate, const Bf* up, int width, Bf* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Block * width) return;
  const int j = Fused ? i + i / width * width : i;
  const uint4 g = reinterpret_cast<const uint4*>(gate)[j];
  const uint4 u = reinterpret_cast<const uint4*>(up)[j];
  reinterpret_cast<uint4*>(out)[i] = make_uint4(swiglu_pair(g.x, u.x), swiglu_pair(g.y, u.y),
                                               swiglu_pair(g.z, u.z), swiglu_pair(g.w, u.w));
}

__global__ void convert(const float* x, Bf* out, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = __float2bfloat16(x[i]);
}

__global__ void widen(const Bf* x, float* out, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = __bfloat162float(x[i]);
}

__global__ void sum_bf16_pair(const Bf* a, const Bf* b, Bf* out_a, Bf* out_b, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const Bf v = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    out_a[i] = v;
    out_b[i] = v;
  }
}

__global__ void sum_f32_pair_to_bf16(const float* a, const float* b, Bf* out_a, Bf* out_b, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const Bf v = __float2bfloat16_rn(a[i] + b[i]);
    out_a[i] = v;
    out_b[i] = v;
  }
}

// One CTA per query. Warp-cooperative dot products followed by a stable
// softmax and a channel-parallel value reduction.
template <int LocalQHeads, int LocalKVHeads>
__global__ void attend(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                       const Bf* block_k, const Bf* block_v, int position, Bf* out,
                       const int* device_position = nullptr, bool only_short = false) {
  constexpr int LocalKV = LocalKVHeads * D;
  if (device_position) position = *device_position;
  if (only_short && !short_attention(position)) return;
  __shared__ float scores[W + Block];
  __shared__ float reductions[Threads];
  const int tid = threadIdx.x;
  const int qrow = blockIdx.x / LocalQHeads;
  const int kvhead = (blockIdx.x % LocalQHeads) / (LocalQHeads / LocalKVHeads);
  const int begin = max(0, position + qrow - W + 1);
  const int count = position + Block - begin;
  query += blockIdx.x * D;
  for (int i = tid / 32; i < count; i += Threads / 32) {
    const int pos = begin + i;
    const Bf* key = (pos < position ? ring_k + (pos % W) * LocalKV : block_k + (pos - position) * LocalKV)
                   + kvhead * D;
    float dot = 0;
    for (int j = tid % 32; j < D; j += 32)
      dot += __bfloat162float(query[j]) * __bfloat162float(key[j]);
    for (int offset = 16; offset; offset /= 2)
      dot += __shfl_down_sync(0xffffffff, dot, offset);
    if (tid % 32 == 0) scores[i] = dot * rsqrtf(float(D));
  }
  __syncthreads();
  float local_max = -CUDART_INF_F;
  for (int i = tid; i < count; i += Threads) local_max = fmaxf(local_max, scores[i]);
  reductions[tid] = local_max;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (tid < stride) reductions[tid] = fmaxf(reductions[tid], reductions[tid + stride]);
    __syncthreads();
  }
  const float peak = reductions[0];
  __syncthreads();
  float sum = 0;
  for (int i = tid; i < count; i += Threads) {
    scores[i] = expf(scores[i] - peak);
    sum += scores[i];
  }
  reductions[tid] = sum;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (tid < stride) reductions[tid] += reductions[tid + stride];
    __syncthreads();
  }
  float value = 0;
  for (int i = 0; i < count; ++i) {
    const int pos = begin + i;
    const Bf* row = pos < position ? ring_v + (pos % W) * LocalKV : block_v + (pos - position) * LocalKV;
    value += scores[i] * __bfloat162float(row[kvhead * D + tid]);
  }
  out[blockIdx.x * D + tid] = __float2bfloat16(value / reductions[0]);
}

// Split long windows across CTAs. Each warp streams one subset of rows
// and accumulates a local online softmax in registers.
constexpr int MaxSplits = (W + Block + AttentionTile - 1) / AttentionTile;

template <int LocalQHeads, int LocalKVHeads>
__global__ void attend_split(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                             const Bf* block_k, const Bf* block_v, int position,
                             float* partial, const int* device_position = nullptr) {
  constexpr int LocalKV = LocalKVHeads * D;
  if (device_position) position = *device_position;
  if (short_attention(position) || int(blockIdx.y) * AttentionTile >= min(position, W - 1) + Block)
    return;
  constexpr int Warps = Threads / 32;
  __shared__ float numerators[Warps][D];
  __shared__ float peaks[Warps], sums[Warps];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int query_idx = blockIdx.x;
  const int kvhead = (query_idx % LocalQHeads) / (LocalQHeads / LocalKVHeads);
  const int begin = max(0, position + query_idx / LocalQHeads - W + 1);
  const int first = begin + blockIdx.y * AttentionTile;
  const int end = min(first + AttentionTile, position + Block);
  float peak = -CUDART_INF_F, sum = 0.f;
  float acc[4] = {};
  const auto* q = reinterpret_cast<const __nv_bfloat162*>(query + query_idx * D);
  const float2 q0 = __bfloat1622float2(q[2 * lane]);
  const float2 q1 = __bfloat1622float2(q[2 * lane + 1]);
  for (int pos = first + warp; pos < end; pos += Warps) {
    const int offset = (pos < position ? pos % W : pos - position) * LocalKV + kvhead * D;
    const auto* k = reinterpret_cast<const __nv_bfloat162*>(
        (pos < position ? ring_k : block_k) + offset);
    const auto* v = reinterpret_cast<const __nv_bfloat162*>(
        (pos < position ? ring_v : block_v) + offset);
    const float2 k0 = __bfloat1622float2(k[2 * lane]);
    const float2 k1 = __bfloat1622float2(k[2 * lane + 1]);
    float dot = q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y;
    for (int delta = 16; delta; delta /= 2) dot += __shfl_down_sync(0xffffffff, dot, delta);
    const float score = __shfl_sync(0xffffffff, dot, 0) * rsqrtf(float(D));
    const float next = fmaxf(peak, score);
    const float carry = __expf(peak - next);
    const float weight = __expf(score - next);
    sum = sum * carry + weight;
    peak = next;
    const float2 v0 = __bfloat1622float2(v[2 * lane]);
    const float2 v1 = __bfloat1622float2(v[2 * lane + 1]);
    acc[0] = acc[0] * carry + weight * v0.x;
    acc[1] = acc[1] * carry + weight * v0.y;
    acc[2] = acc[2] * carry + weight * v1.x;
    acc[3] = acc[3] * carry + weight * v1.y;
  }
  if (lane == 0) {
    peaks[warp] = peak;
    sums[warp] = sum;
  }
  for (int i = 0; i < 4; ++i) numerators[warp][lane * 4 + i] = acc[i];
  __syncthreads();
  peak = -CUDART_INF_F;
  for (int i = 0; i < Warps; ++i) peak = fmaxf(peak, peaks[i]);
  sum = 0.f;
  float numerator = 0.f;
  for (int i = 0; i < Warps; ++i) {
    const float factor = sums[i] > 0.f ? __expf(peaks[i] - peak) : 0.f;
    sum += factor * sums[i];
    numerator += factor * numerators[i][threadIdx.x];
  }
  partial += (query_idx * MaxSplits + blockIdx.y) * (D + 2);
  partial[threadIdx.x] = numerator;
  if (threadIdx.x == 0) {
    partial[D] = peak;
    partial[D + 1] = sum;
  }
}

// Reuse each 128-bit K/V load across all 32 queries in one KV group.
constexpr int GqaTile = 32, QPerKV = QHeads / KVHeads, GqaRows = Block * QPerKV;
constexpr int GqaSplits = (W + Block + GqaTile - 1) / GqaTile;
constexpr int GqaShortRows = 16;

template <int LocalKVHeads>
__device__ __forceinline__ void stage_gqa_short(const Bf* ring, const Bf* block, int position,
                                                int head, int begin, int count, int padded, Bf* tile) {
  constexpr int Vectors = D / VectorWidth;
  auto* dst = reinterpret_cast<uint4*>(tile);
  for (int i = threadIdx.x; i < padded * Vectors; i += Threads) {
    const int row = i / Vectors;
    const int pos = begin + row;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (row < count) {
      const int slot = pos < position ? pos % W : pos - position;
      const Bf* src = (pos < position ? ring : block) + (slot * LocalKVHeads + head) * D;
      value = reinterpret_cast<const uint4*>(src)[i % Vectors];
    }
    dst[i] = value;
  }
}

// Each CTA produces 16 queries from one KV group. The entire short window
// fits in one CTA, so softmax needs neither global partials nor a merge.
template <int LocalQHeads, int LocalKVHeads>
__global__ void gqa_attention_short(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                                     const Bf* block_k, const Bf* block_v, int position, Bf* out,
                                     const int* device_position, bool only_short) {
  using namespace nvcuda::wmma;
  constexpr int Tile = 16, Rows = GqaShortRows, ProbStride = 2 * AttentionTile;
  static_assert(LocalQHeads / LocalKVHeads == QPerKV && GqaRows % Rows == 0);
  static_assert(AttentionTile == Warps * GqaTile && D == Warps * GqaTile);
  if (device_position) position = *device_position;
  if (only_short && !short_attention(position)) return;

  __shared__ __align__(32) Bf kv[AttentionTile * D];  // K during QK, V during PV
  __shared__ __align__(32) Bf q_or_probs[Rows][ProbStride];
  __shared__ __align__(32) float scores[Rows * AttentionTile];  // reused for PV output tiles
  const int tid = threadIdx.x, warp = tid / Warp, lane = tid % Warp;
  const int head = blockIdx.x, first_query = blockIdx.y * Rows;
  const int begin = max(0, position + first_query / QPerKV - W + 1);
  const int count = position + Block - begin;
  const int padded = (count + Tile - 1) / Tile * Tile;

  for (int i = tid; i < Rows * D / VectorWidth; i += Threads) {
    const int row = i / (D / VectorWidth);
    const int qr = first_query + row;
    const int qidx = qr / QPerKV * LocalQHeads + head * QPerKV + qr % QPerKV;
    const int col = i % (D / VectorWidth);
    reinterpret_cast<uint4*>(q_or_probs[row])[col] =
        reinterpret_cast<const uint4*>(query + qidx * D)[col];
  }
  stage_gqa_short<LocalKVHeads>(ring_k, block_k, position, head, begin, count, padded, kv);
  __syncthreads();

  fragment<matrix_a, Tile, Tile, Tile, Bf, row_major> a;
  fragment<matrix_b, Tile, Tile, Tile, Bf, col_major> k;
  fragment<accumulator, Tile, Tile, Tile, float> c;
  for (int t = warp * GqaTile; t < min((warp + 1) * GqaTile, padded); t += Tile) {
    fill_fragment(c, 0.f);
#pragma unroll
    for (int d = 0; d < D; d += Tile) {
      load_matrix_sync(a, &q_or_probs[0][d], ProbStride);
      load_matrix_sync(k, kv + t * D + d, D);
      mma_sync(c, a, k, c);
    }
    store_matrix_sync(scores + t, c, AttentionTile, mem_row_major);
  }
  __syncthreads();

  stage_gqa_short<LocalKVHeads>(ring_v, block_v, position, head, begin, count, padded, kv);
  for (int row = warp; row < Rows; row += Warps) {
    const int qrow = (first_query + row) / QPerKV;
    const int left = max(0, position + qrow - W + 1) - begin;
    constexpr int PerLane = AttentionTile / Warp;
    float logits[PerLane];
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      logits[j] = i >= left && i < count ? scores[row * AttentionTile + i] * rsqrtf(float(D))
                                         : -CUDART_INF_F;
      peak = fmaxf(peak, logits[j]);
    }
#pragma unroll
    for (int offset = Warp / 2; offset; offset /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      logits[j] = i >= left && i < count ? expf(logits[j] - peak) : 0.f;
      sum += logits[j];
    }
    const float inverse_sum = 1.f / warp_sum(sum);
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      if (i >= padded) continue;
      const float prob = logits[j] * inverse_sum;
      const Bf hi = __float2bfloat16(prob);
      // Compensate for the conversion to the BF16 tensor core input.
      q_or_probs[row][i] = hi;
      q_or_probs[row][AttentionTile + i] = __float2bfloat16(prob - __bfloat162float(hi));
    }
  }
  __syncthreads();

  fragment<matrix_b, Tile, Tile, Tile, Bf, row_major> v;
  float* scratch = scores + warp * Tile * Tile;
  for (int d = warp * GqaTile; d < (warp + 1) * GqaTile; d += Tile) {
    fill_fragment(c, 0.f);
    for (int t = 0; t < padded; t += Tile) {
      load_matrix_sync(v, kv + t * D + d, D);
      load_matrix_sync(a, &q_or_probs[0][t], ProbStride);
      mma_sync(c, a, v, c);
      load_matrix_sync(a, &q_or_probs[0][AttentionTile + t], ProbStride);
      mma_sync(c, a, v, c);
    }
    store_matrix_sync(scratch, c, Tile, mem_row_major);
    __syncwarp();
    for (int i = lane; i < Rows * Tile; i += Warp) {
      const int qr = first_query + i / Tile;
      const int qidx = qr / QPerKV * LocalQHeads + head * QPerKV + qr % QPerKV;
      out[qidx * D + d + i % Tile] = __float2bfloat16(scratch[i]);
    }
    __syncwarp();
  }
}

template <int LocalQHeads, int LocalKVHeads>
__global__ void gqa_attention(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                              const Bf* block_k, const Bf* block_v, int position,
                              float* partial, const int* device_position) {
  constexpr int LocalKV = LocalKVHeads * D;
  static_assert(LocalQHeads / LocalKVHeads == QPerKV);
  if (device_position) position = *device_position;
  if (short_attention(position)) return;
  using namespace nvcuda::wmma;
  __shared__ __align__(32) Bf qs[GqaRows][D], ks[GqaTile][D], vs[GqaTile][D];
  __shared__ __align__(32) float scores[GqaRows][GqaTile];
  __shared__ __align__(32) Bf probs[GqaRows][GqaTile];
  __shared__ __align__(32) float scratch[4][16][16];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int head = blockIdx.x;
  const int begin = max(0, position - W + 1);
  const int first = begin + blockIdx.y * GqaTile;
  const int end = min(first + GqaTile, position + Block);
  if (first >= end) return;
  for (int i = tid; i < GqaTile * D / 8; i += Threads) {
    const int row = i / (D / 8), col = i % (D / 8);
    const int pos = first + row;
    const int qidx = (row / QPerKV) * LocalQHeads + head * QPerKV + row % QPerKV;
    reinterpret_cast<uint4*>(qs[row])[col] = reinterpret_cast<const uint4*>(query + qidx * D)[col];
    uint4 k = make_uint4(0, 0, 0, 0), v = k;
    if (pos < end) {
      const int off = (pos < position ? pos % W : pos - position) * LocalKV + head * D;
      k = reinterpret_cast<const uint4*>((pos < position ? ring_k : block_k) + off)[col];
      v = reinterpret_cast<const uint4*>((pos < position ? ring_v : block_v) + off)[col];
    }
    reinterpret_cast<uint4*>(ks[row])[col] = k;
    reinterpret_cast<uint4*>(vs[row])[col] = v;
  }
  __syncthreads();
  fragment<matrix_a, 16, 16, 16, Bf, row_major> a;
  fragment<matrix_b, 16, 16, 16, Bf, col_major> b;
  fragment<accumulator, 16, 16, 16, float> c;
  fill_fragment(c, 0.f);
  for (int d = 0; d < D; d += 16) {
    load_matrix_sync(a, &qs[16 * (warp / 2)][d], D);
    load_matrix_sync(b, &ks[16 * (warp % 2)][d], D);
    mma_sync(c, a, b, c);
  }
  store_matrix_sync(&scores[16 * (warp / 2)][16 * (warp % 2)], c, GqaTile, mem_row_major);
  __syncthreads();
  // Each warp reduces one query row at a time. The left edge advances
  // for each proposal token, while all proposal K/V remain visible.
  for (int qr = warp; qr < GqaRows; qr += 4) {
    const int qrow = qr / QPerKV, qidx = qrow * LocalQHeads + head * QPerKV + qr % QPerKV;
    const int pos = first + lane;
    const bool valid = pos < end && pos >= max(0, position + qrow - W + 1);
    const float score = valid ? scores[qr][lane] * rsqrtf(float(D)) : -CUDART_INF_F;
    float peak = score;
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    const float value = valid ? __expf(score - peak) : 0.f;
    probs[qr][lane] = __float2bfloat16(value);
    float sum = value;
    for (int i = 16; i; i /= 2) sum += __shfl_xor_sync(0xffffffff, sum, i);
    if (lane == 0) {
      float* dest = partial + (qidx * GqaSplits + blockIdx.y) * (D + 2);
      dest[D] = peak;
      dest[D + 1] = sum;
    }
  }
  __syncthreads();
  // Multiply the BF16 exponentials relative to the tile maximum by the shared
  // values. The cross-tile merge uses the FP32 peaks and denominators.
  fragment<matrix_b, 16, 16, 16, Bf, row_major> v;
  for (int d = (warp % 2) * 64; d < (warp % 2 + 1) * 64; d += 16) {
    fill_fragment(c, 0.f);
    for (int t = 0; t < GqaTile; t += 16) {
      load_matrix_sync(a, &probs[(warp / 2) * 16][t], GqaTile);
      load_matrix_sync(v, &vs[t][d], D);
      mma_sync(c, a, v, c);
    }
    store_matrix_sync(&scratch[warp][0][0], c, 16, mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
      const int qr = (warp / 2) * 16 + i / 16;
      const int qidx = (qr / QPerKV) * LocalQHeads + head * QPerKV + qr % QPerKV;
      partial[(qidx * GqaSplits + blockIdx.y) * (D + 2) + d + i % 16] = scratch[warp][i / 16][i % 16];
    }
    __syncwarp();
  }
}

template <int Slots, int TileSize>
__global__ void merge_attention(const float* partial, int splits, Bf* out,
                                const int* device_position) {
  if (device_position) {
    const int position = *device_position;
    if (short_attention(position)) return;
    splits = (min(position, W - 1) + Block + TileSize - 1) / TileSize;
  }
  partial += blockIdx.x * Slots * (D + 2);
  __shared__ float factors[Slots], denominator;
  if (threadIdx.x == 0) {
    float peak = -CUDART_INF_F;
    for (int i = 0; i < splits; ++i) peak = fmaxf(peak, partial[i * (D + 2) + D]);
    float sum = 0.f;
    for (int i = 0; i < splits; ++i) {
      const float* tile = partial + i * (D + 2);
      factors[i] = __expf(tile[D] - peak);
      sum += factors[i] * tile[D + 1];
    }
    denominator = sum;
  }
  __syncthreads();
  float numerator = 0.f;
  for (int i = 0; i < splits; ++i)
    numerator += factors[i] * partial[i * (D + 2) + threadIdx.x];
  out[blockIdx.x * D + threadIdx.x] = __float2bfloat16(numerator / denominator);
}

__global__ void input_ids(int64_t* ids, int* anchor_out, int anchor,
                          int* position_out, int position, float* temperature_out, float temperature,
                          std::uint64_t* seed_out, std::uint64_t seed,
                          const int* next = nullptr, const int* accepted = nullptr) {
  if (next) anchor = *next;
  if (accepted) position += *accepted + 1;
  ids[threadIdx.x] = threadIdx.x ? DFlash2::mask_token : anchor;
  if (threadIdx.x == 0) {
    *anchor_out = anchor;
    if (position_out) *position_out = position;
    if (temperature_out) {
      *temperature_out = temperature;
      *seed_out = seed;
    }
  }
}

__global__ void best16(const float* values, const int* ids, float* out_values, int* out_ids) {
  constexpr int Pool = kernels::draft::CANDIDATES;
  __shared__ float scores[Pool];
  __shared__ head::Candidate best[Threads];
  const int tid = threadIdx.x;
  values += blockIdx.x * Pool;
  ids += blockIdx.x * Pool;
  for (int i = tid; i < Pool; i += Threads) scores[i] = values[i];
  __syncthreads();
  for (int rank = 0; rank < 16; ++rank) {
    head::Candidate local{-CUDART_INF_F, INT_MAX};
    for (int i = tid; i < Pool; i += Threads)
      if (scores[i] > local.val || (scores[i] == local.val && ids[i] < local.global_id))
        local = {scores[i], ids[i]};
    best[tid] = local;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride /= 2) {
      if (tid < stride) {
        const auto other = best[tid + stride];
        if (other.val > best[tid].val ||
            (other.val == best[tid].val && other.global_id < best[tid].global_id))
          best[tid] = other;
      }
      __syncthreads();
    }
    const auto winner = best[0];
    __syncthreads();
    if (tid == 0) {
      out_values[blockIdx.x * 16 + rank] = winner.val;
      out_ids[blockIdx.x * 16 + rank] = winner.global_id;
    }
    for (int i = tid; i < Pool; i += Threads)
      if (ids[i] == winner.global_id) scores[i] = -CUDART_INF_F;
    __syncthreads();
  }
}

enum class ShardMode { Replicated, RowSlice, ColSlice };

struct Linear {
  const Bf* bf16 = nullptr;
  head::Nvfp4Matrix packed;
  kernels::dense::Matrix fp8;
  int rows = 0, cols = 0;
};

struct Conv {
  const Bf* base;
  Linear projection;
};

struct DraftLayer {
  const Bf *pre, *post, *qnorm, *knorm;
  Conv attention, mlp;
  Linear q, k, v, o, gate, up, down;
  Linear qkv, gate_up;
  Bf *keys, *values;
};
}  // namespace

namespace {
struct DraftProfile {
  enum Stage { Commit, Embedding, Linear, Attention, Conv, Comm, Head, Selector, Count };
  struct Span {
    cudaEvent_t begin = nullptr, end = nullptr;
    Stage stage;
    ~Span() {
      if (begin) cudaEventDestroy(begin);
      if (end) cudaEventDestroy(end);
    }
  };
  cudaStream_t stream;
  bool enabled;
  bool capturing = false;
  bool pending_commit = false;
  std::array<Span, 64> spans;
  int used = 0, rounds = 0, commits = 0;
  int position = 0;
  std::array<double, Count> totals{};

  void begin(Stage stage) {
    if (!enabled) return;
    auto& span = spans.at(used);
    if (!span.begin) CUDA_CHECK(cudaEventCreate(&span.begin));
    if (!span.end) CUDA_CHECK(cudaEventCreate(&span.end));
    span.stage = stage;
    CUDA_CHECK(cudaEventRecordWithFlags(span.begin, stream, capturing ? cudaEventRecordExternal : 0));
  }

  void end() {
    if (enabled)
      CUDA_CHECK(cudaEventRecordWithFlags(spans.at(used++).end, stream, capturing ? cudaEventRecordExternal : 0));
  }

  void finish(int current_position) {
    if (!enabled || used == 0) return;
    if (pending_commit) ++commits;
    pending_commit = false;
    // Profiling is opt-in. This wait is excluded from the GPU stage totals.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < used; ++i) {
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, spans[i].begin, spans[i].end));
      totals[spans[i].stage] += ms;
    }
    used = 0;
    position = current_position;
    ++rounds;
  }

  ~DraftProfile() { print(); }

  void print() const {
    if (!rounds) return;
    const char* names[Count] = {"commit", "embed/final_norm", "5L linear", "5L attn",
                                "5L conv/norm", "5L allreduce", "head/topk", "selector"};
    std::fprintf(stderr, "DFlash2 profile (%d rounds, final position %d)", rounds, position);
    double total = 0;
    for (int i = 0; i < Count; ++i) {
      const double mean = totals[i] / rounds;
      total += mean;
      std::fprintf(stderr, " | %s %.4f ms", names[i], mean);
    }
    std::fprintf(stderr, " | stages %.4f ms", total);
    if (commits)
      std::fprintf(stderr, " | commit actual %.4f ms (%d commits)", totals[Commit] / commits, commits);
    std::fprintf(stderr, "\n");
  }

  void reset() {
    print();
    used = rounds = commits = 0;
    pending_commit = false;
    totals.fill(0);
  }
};
}  // namespace

struct DFlash2::Impl {
  cudaStream_t s;
  TpRuntime* tp = nullptr;
  int tp_size = 1;
  int tp_rank = 0;
  int q_heads = QHeads, kv_heads = KVHeads;
  int q_dim = Q, kv_dim = KV, i_dim = I;
  bool shard_fp32 = false;
  DraftProfile profile;
  int length = 0;
  int* device_position = nullptr;
  bool warmed = false;
  bool gqa = false;
  std::array<cudaGraphExec_t, MaxSplits + 2> graphs{};
  std::array<int, MaxSplits + 2> graph_profile_spans{};
  cudaGraphExec_t commit_graph = nullptr;
  draft::RoundInputs round;
  Bf* commit_taps = nullptr;
  Bf* undo = nullptr;
  ~Impl() {
    if (commit_graph) cudaGraphExecDestroy(commit_graph);
    for (auto graph : graphs)
      if (graph) cudaGraphExecDestroy(graph);
  }

  std::size_t ring_bytes() const { return std::size_t(W) * kv_dim * sizeof(Bf); }

  static int attention_splits(int position) {
    if (short_attention(position)) return 0;
    return (std::min(position, W - 1) + Block + AttentionTile - 1) / AttentionTile;
  }
  std::vector<DeviceBuffer> buffers;
  kernels::draft::Bf16Gemm gemm;
  std::array<DraftLayer, LayerCount> layers;
  kernels::dense::Matrix all_commit_kv;
  Bf* all_commit_kv_out = nullptr;
  CommitRings commit_rings{};
  Linear fc, selector;
  Bf* padded_taps = nullptr;
  const Bf *hidden_norm = nullptr, *final_norm = nullptr, *pred = nullptr, *succ = nullptr;
  Bf *ctx = nullptr, *commit_k = nullptr, *commit_v = nullptr, *x = nullptr, *normed = nullptr;
  Bf *convolved = nullptr, *coeff = nullptr;
  Bf *q = nullptr, *key = nullptr, *value = nullptr, *block_key = nullptr, *attention = nullptr;
  Bf *projection = nullptr, *gate = nullptr, *up = nullptr, *projected = nullptr;
  Bf *qkv = nullptr, *gate_up = nullptr;
  float* attention_partial = nullptr;
  float* partial_f32 = nullptr;
  float *fp4_scratch = nullptr, *lattice = nullptr, *confidence = nullptr;
  int* tokens = nullptr;
  float* temperature = nullptr;
  std::uint64_t* seed = nullptr;
  draft::DFlash2Support support{};
  head::Nvfp4Matrix target_head;
  kernels::draft::DFlash2DraftHead draft_head;
  DFlash2Head* sharded_head = nullptr;
  const Bf* embed = nullptr;
  const float* embed_norm = nullptr;
  Bf* embeddings = nullptr;
  int64_t* ids = nullptr;
  float* embed_output = nullptr;
  std::filesystem::path dump_dir;
  const float selector_temp = dflash2_env::read_float("INGINE_DFLASH2_SELECTOR_TEMP", 1.f);
  const float edge_scale = dflash2_env::read_float("INGINE_DFLASH2_EDGE_SCALE", 1.f, true);
  const bool cumulative = std::getenv("INKLING_DFLASH2_CUMULATIVE_CONFIDENCE") != nullptr;
  const bool fused_selector = enabled_by_default("INGINE_DFLASH2_FUSED_SELECTOR");
  const bool fast_kernels = enabled_by_default("INGINE_DFLASH2_FAST_KERNELS");
  bool direct_nvfp4 = false;
  bool fused_embed = false;
  bool fused_head = false, small_head = false;
  bool dump_written = false;
  int dump_round = 0, proposal_round = 0;
  float *unary = nullptr, *pool_values = nullptr, *top_values = nullptr;
  int *anchor_dev = nullptr, *pool_ids = nullptr, *top_ids = nullptr;
  void* top_workspace = nullptr;

  template <typename T = Bf>
  T* allocate(std::size_t n) {
    buffers.emplace_back(n * sizeof(T));
    return static_cast<T*>(buffers.back().p);
  }

  Linear concatenate_rows(std::initializer_list<Linear*> parts) {
    const Linear& first = **parts.begin();
    const bool fp8 = first.fp8.w != nullptr;
    const bool fp4 = first.packed.codes != nullptr;
    // The GEMV kernels tile 16 output rows independently of N. BF16 uses
    // cuBLASLt, whose accumulation algorithm can depend on N.
    if (first.cols != H || (!fp8 && !fp4)) return {};
    int rows = 0;
    for (const auto* part : parts) {
      if (part->rows % 16 || part->cols != first.cols) return {};
      // NVFP4 uses one matrix-wide decode scale. Repacking with a common
      // scale would change weights, so keep separate GEMMs if scales differ.
      if (fp8 ? !part->fp8.w : (!part->packed.codes || part->packed.outer_scale != first.packed.outer_scale))
        return {};
      rows += part->rows;
    }

    const int code_stride = fp8 ? H : H / 2;
    const int scale_stride = fp8 ? sizeof(float) : H / 16;
    auto* codes = allocate<std::uint8_t>(std::size_t(rows) * code_stride);
    auto* scales = allocate<std::uint8_t>(std::size_t(rows) * scale_stride);
    const float outer = first.packed.outer_scale;
    std::array<const void*, 6> old_storage{};
    int old_count = 0;
    int offset = 0;
    for (auto* part : parts) {
      auto* dst_codes = codes + std::size_t(offset) * code_stride;
      auto* dst_scales = scales + std::size_t(offset) * scale_stride;
      const void* src_codes = fp8 ? part->fp8.w : part->packed.codes;
      const void* src_scales = fp8 ? static_cast<const void*>(part->fp8.scale) : part->packed.scales;
      CUDA_CHECK(cudaMemcpyAsync(dst_codes, src_codes, std::size_t(part->rows) * code_stride,
                                 cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(dst_scales, src_scales, std::size_t(part->rows) * scale_stride,
                                 cudaMemcpyDeviceToDevice, s));
      old_storage[old_count++] = src_codes;
      old_storage[old_count++] = src_scales;
      // K/V commit still uses the individual row views and the FP8 BF16 mirrors.
      if (fp8) part->fp8 = {dst_codes, reinterpret_cast<const float*>(dst_scales), part->rows, H};
      else part->packed = {dst_codes, dst_scales, outer, part->rows, 0};
      offset += part->rows;
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (auto& buffer : buffers)
      if (buffer.p && std::find(old_storage.begin(), old_storage.end(), buffer.p) != old_storage.end())
        buffer = DeviceBuffer{};

    Linear fused;
    fused.rows = rows;
    fused.cols = H;
    if (fp8) fused.fp8 = {codes, reinterpret_cast<const float*>(scales), rows, H};
    else fused.packed = {codes, scales, outer, rows, 0};
    return fused;
  }

  void pack_commit_weights() {
    const int rows = LayerCount * 2 * kv_dim;
    auto* codes = allocate<uint8_t>(std::size_t(rows) * H);
    auto* scales = allocate<float>(rows);
    int offset = 0;
    // QKV may already own the individual K/V views. Keep its proposal layout intact.
    for (int i = 0; i < LayerCount; ++i) {
      const auto& layer = layers[i];
      commit_rings.layer[i] = {layer.keys, layer.values, layer.knorm};
      for (const auto* part : {&layer.k, &layer.v}) {
        CUDA_CHECK(cudaMemcpyAsync(codes + std::size_t(offset) * H, part->fp8.w, std::size_t(kv_dim) * H,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(scales + offset, part->fp8.scale, kv_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        offset += kv_dim;
      }
    }
    all_commit_kv = {codes, scales, rows, H};
    all_commit_kv_out = allocate(Block * rows);
  }

  Impl(const std::filesystem::path& path, cudaStream_t stream, bool nvfp4,
       TpRuntime* tp_rt, int shard_size, int shard_rank)
      : s(stream),
        tp(tp_rt),
        tp_size(tp_rt ? tp_rt->layout.tp_size : shard_size),
        tp_rank(tp_rt ? tp_rt->layout.tp_rank : shard_rank),
        q_heads(QHeads / tp_size),
        kv_heads(KVHeads / tp_size),
        q_dim(Q / tp_size),
        kv_dim(KV / tp_size),
        i_dim(I / tp_size),
        shard_fp32(tp_size == 2 && dflash2_shard_fp32()),
        profile{stream, std::getenv("INKLING_DFLASH2_PROFILE") != nullptr && tp_rank == 0} {
    if ((tp_size != 1 && tp_size != 2) || tp_rank < 0 || tp_rank >= tp_size)
      throw std::invalid_argument("DFlash2 supports tp_size 1 or 2 and tp_rank in [0, tp_size)");
    if (const auto* dir = std::getenv("INKLING_DFLASH2_DUMP")) {
      if (tp_size != 1)
        throw std::invalid_argument("INKLING_DFLASH2_DUMP requires unsharded DFlash2");
      dump_dir = dir;
      if (const auto* round = std::getenv("INKLING_DFLASH2_DUMP_ROUND")) {
        std::size_t parsed = 0;
        dump_round = std::stoi(round, &parsed);
        if (dump_round < 0 || round[parsed] != '\0')
          throw std::invalid_argument("INKLING_DFLASH2_DUMP_ROUND must be a nonnegative integer");
      }
      std::filesystem::create_directories(dump_dir);
    }
    const auto* precision_env = std::getenv("INKLING_DFLASH2_PRECISION");
    const std::string_view precision = precision_env ? precision_env : nvfp4 ? "" : "fp8";
    if (!precision.empty() && precision != "fp8" && precision != "hybrid")
      throw std::invalid_argument("INKLING_DFLASH2_PRECISION must be fp8 or hybrid");
    if (!precision.empty() && nvfp4)
      throw std::invalid_argument("Choose either INKLING_DFLASH2_PRECISION or --draft-nvfp4");
    const bool hybrid = precision == "hybrid";
    const bool fused_proj = enabled_by_default("INGINE_DFLASH2_FUSED_PROJ");
    const bool fp8_conv = !precision.empty() && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FP8_CONV_PROJ");
    const bool shared_nvfp4 = dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_NVFP4_SHARED_SCALE");
    direct_nvfp4 = dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_NVFP4_DIRECT_BF16");
    fused_embed = fast_kernels && tp_size == 1 && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FUSED_EMBED");
    if (dump_dir.empty())
      device_position = allocate<int>(1);
    gqa = dflash2_gqa(tp_size);
    SafetensorsModel model(path);
    auto upload = [&](const std::string& name, std::vector<std::int64_t> shape, DeviceBuffer& buffer) {
      const auto tensor = model.at(name);
      if (tensor->dtype != "BF16" || tensor->shape != shape)
        throw std::runtime_error("Unexpected DFlash2 tensor shape or dtype: " + name);
      buffer = DeviceBuffer(tensor->bytes);
      const auto bytes = model.read(name);
      buffer.copy_from_host(bytes.data(), bytes.size());
      return static_cast<Bf*>(buffer.p);
    };
    auto load = [&](const std::string& name, std::vector<std::int64_t> shape) {
      buffers.emplace_back();
      return upload(name, std::move(shape), buffers.back());
    };
    auto linear = [&](const std::string& name, int full_rows, int full_cols, bool pack = false,
                      ShardMode shard = ShardMode::Replicated) {
      if (tp_size == 1) shard = ShardMode::Replicated;
      const int rows = shard == ShardMode::RowSlice ? full_rows / tp_size : full_rows;
      const int cols = shard == ShardMode::ColSlice ? full_cols / tp_size : full_cols;
      Linear layer;
      layer.rows = rows;
      layer.cols = cols;
      const bool mlp = name.find(".mlp.") != std::string::npos;
      const bool use_fp8 = pack && !precision.empty() && !(hybrid && mlp);
      const bool use_nvfp4 = pack && !use_fp8 && (nvfp4 || hybrid);
      if (shard == ShardMode::Replicated) {
        if (use_fp8) {
          DeviceBuffer source;
          const auto* weights = upload(name, {full_rows, full_cols}, source);
          auto* codes = allocate<uint8_t>(std::size_t(rows) * cols);
          auto* scale = allocate<float>(rows);
          kernels::dense::fp8_rows(weights, rows, cols, codes, scale, s);
          layer.fp8 = {codes, scale, rows, cols};
          if (name.ends_with(".k_proj.weight") || name.ends_with(".v_proj.weight")) {
            auto* mirror = allocate(std::size_t(rows) * cols);
            kernels::dense::dequant_rows(codes, scale, rows, cols, mirror, s);
            layer.bf16 = mirror;
          }
          CUDA_CHECK(cudaStreamSynchronize(s));
        } else if (use_nvfp4) {
          DeviceBuffer source;
          const auto* weights = upload(name, {full_rows, full_cols}, source);
          const auto elements = std::size_t(rows) * cols;
          auto* codes = allocate<uint8_t>(elements / 2);
          auto* scales = allocate<uint8_t>(elements / 16);
          const float scale = head::nvfp4_outer_scale(weights, elements, s);
          head::nvfp4_pack_rows(weights, rows, cols, scale, codes, scales, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.packed = {codes, scales, scale, rows, 0};
        } else {
          layer.bf16 = load(name, {full_rows, full_cols});
        }
      } else if (shard == ShardMode::RowSlice) {
        DeviceBuffer source;
        const auto* full_weights = upload(name, {full_rows, full_cols}, source);
        const auto* weights = full_weights + std::size_t(tp_rank) * rows * cols;
        if (use_fp8) {
          auto* codes = allocate<uint8_t>(std::size_t(rows) * cols);
          auto* scale = allocate<float>(rows);
          kernels::dense::fp8_rows(weights, rows, cols, codes, scale, s);
          layer.fp8 = {codes, scale, rows, cols};
          // Bulk context commit uses the same quantized K/V weights through the
          // BF16 GEMM path. Keep mirrors only for the two commit projections.
          if (name.ends_with(".k_proj.weight") || name.ends_with(".v_proj.weight")) {
            auto* mirror = allocate(std::size_t(rows) * cols);
            kernels::dense::dequant_rows(codes, scale, rows, cols, mirror, s);
            layer.bf16 = mirror;
          }
          CUDA_CHECK(cudaStreamSynchronize(s));
        } else if (use_nvfp4) {
          const auto full_elements = std::size_t(full_rows) * full_cols;
          const auto elements = std::size_t(rows) * cols;
          auto* codes = allocate<uint8_t>(elements / 2);
          auto* scales = allocate<uint8_t>(elements / 16);
          // Calibrate on the full tensor so the outer scale matches unsharded packing.
          const float scale = head::nvfp4_outer_scale(full_weights, full_elements, s);
          head::nvfp4_pack_rows(weights, rows, cols, scale, codes, scales, s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.packed = {codes, scales, scale, rows, 0};
        } else {
          auto* dst = allocate(std::size_t(rows) * cols);
          CUDA_CHECK(cudaMemcpyAsync(dst, weights, std::size_t(rows) * cols * sizeof(Bf),
                                     cudaMemcpyDeviceToDevice, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.bf16 = dst;
        }
      } else {
        // ShardMode::ColSlice (row-parallel o_proj / down_proj): quantize the full row first so
        // per-row FP8 scales / NVFP4 outer scale and codes match unsharded DFlash2 bit-for-bit.
        DeviceBuffer source;
        const auto* full_weights = upload(name, {full_rows, full_cols}, source);
        if (use_fp8) {
          DeviceBuffer full_codes_buf(std::size_t(full_rows) * full_cols);
          auto* scale = allocate<float>(full_rows);
          kernels::dense::fp8_rows(full_weights, full_rows, full_cols, full_codes_buf.p, scale, s);
          auto* codes = allocate<uint8_t>(std::size_t(rows) * cols);
          const auto* src_codes = static_cast<const uint8_t*>(full_codes_buf.p) + std::size_t(tp_rank) * cols;
          CUDA_CHECK(cudaMemcpy2DAsync(codes, cols, src_codes, full_cols, cols, rows,
                                       cudaMemcpyDeviceToDevice, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.fp8 = {codes, scale, rows, cols};
        } else if (use_nvfp4) {
          const auto full_elements = std::size_t(full_rows) * full_cols;
          const float scale = head::nvfp4_outer_scale(full_weights, full_elements, s);
          DeviceBuffer full_codes_buf(full_elements / 2);
          DeviceBuffer full_scales_buf(full_elements / 16);
          head::nvfp4_pack_rows(full_weights, full_rows, full_cols, scale,
                                static_cast<uint8_t*>(full_codes_buf.p),
                                static_cast<uint8_t*>(full_scales_buf.p), s);
          const auto elements = std::size_t(rows) * cols;
          auto* codes = allocate<uint8_t>(elements / 2);
          auto* scales = allocate<uint8_t>(elements / 16);
          const auto* src_codes = static_cast<const uint8_t*>(full_codes_buf.p) + std::size_t(tp_rank) * (cols / 2);
          const auto* src_scales = static_cast<const uint8_t*>(full_scales_buf.p) + std::size_t(tp_rank) * (cols / 16);
          CUDA_CHECK(cudaMemcpy2DAsync(codes, cols / 2, src_codes, full_cols / 2, cols / 2, rows,
                                       cudaMemcpyDeviceToDevice, s));
          CUDA_CHECK(cudaMemcpy2DAsync(scales, cols / 16, src_scales, full_cols / 16, cols / 16, rows,
                                       cudaMemcpyDeviceToDevice, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.packed = {codes, scales, scale, rows, 0};
        } else {
          auto* dst = allocate(std::size_t(rows) * cols);
          const auto* src = full_weights + std::size_t(tp_rank) * cols;
          CUDA_CHECK(cudaMemcpy2DAsync(dst, cols * sizeof(Bf), src, full_cols * sizeof(Bf),
                                       cols * sizeof(Bf), rows, cudaMemcpyDeviceToDevice, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          layer.bf16 = dst;
        }
      }
      return layer;
    };
    struct ProjectionPart {
      const char* name;
      int rows;
      Linear& out;
    };
    auto projection_group = [&](const std::string& prefix, std::initializer_list<ProjectionPart> parts,
                                bool common_scale) -> Linear {
      if (!common_scale) {
        for (const auto& part : parts)
          part.out = linear(prefix + part.name, part.rows, H, true, ShardMode::RowSlice);
        return {};
      }
      // Calibrate across full checkpoint matrices on every rank, then pack only local rows.
      // FUSED_PROJ can switch launch layouts independently with exactly the same packed weights.
      std::vector<DeviceBuffer> sources(parts.size());
      float outer = 0.f;
      int index = 0, rows = 0;
      for (const auto& part : parts) {
        const auto* weights = upload(prefix + part.name, {part.rows, H}, sources[index++]);
        outer = std::max(outer, head::nvfp4_outer_scale(weights, std::size_t(part.rows) * H, s));
        rows += part.rows / tp_size;
      }
      auto* codes = allocate<uint8_t>(std::size_t(rows) * (H / 2));
      auto* scales = allocate<uint8_t>(std::size_t(rows) * (H / 16));
      index = 0;
      int offset = 0;
      for (const auto& part : parts) {
        const int local_rows = part.rows / tp_size;
        const auto* weights = static_cast<const Bf*>(sources[index++].p) + std::size_t(tp_rank) * local_rows * H;
        auto* local_codes = codes + std::size_t(offset) * (H / 2);
        auto* local_scales = scales + std::size_t(offset) * (H / 16);
        head::nvfp4_pack_rows(weights, local_rows, H, outer, local_codes, local_scales, s);
        part.out.rows = local_rows;
        part.out.cols = H;
        part.out.packed = {local_codes, local_scales, outer, local_rows, 0};
        offset += local_rows;
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      Linear group;
      if (fused_proj) {
        group.rows = rows;
        group.cols = H;
        group.packed = {codes, scales, outer, rows, 0};
      }
      return group;
    };
    fc = linear("fc.weight", H, 4 * H);
    if (!precision.empty()) {
      auto* codes = allocate<uint8_t>(std::size_t(H) * 4 * H);
      auto* scale = allocate<float>(H);
      kernels::dense::fp8_rows(fc.bf16, H, 4 * H, codes, scale, s);
      fc.fp8 = {codes, scale, H, 4 * H};
      padded_taps = allocate(Block * 4 * H);
    }
    hidden_norm = load("hidden_norm.weight", {H});
    final_norm = load("norm.weight", {H});
    if (tp_rank == 0) {
      selector = linear("candidate_selector.hidden_projection.weight", Rank, H);
      pred = load("candidate_selector.predecessor_codebook", {Vocabulary, Rank});
      succ = load("candidate_selector.successor_codebook", {Vocabulary, Rank});
    }
    int fp4_width = std::max(i_dim, H);
    bool separate_gate_up = false;
    for (std::size_t i = 0; i < layers.size(); ++i) {
      auto& l = layers[i];
      const std::string prefix = "layers." + std::to_string(i) + ".";
      auto conv = [&](const std::string& name) {
        return Conv{load(prefix + name + ".base_kernel", {2, 2, H}),
                    linear(prefix + name + ".kernel_projection.weight", Coefficients, H, fp8_conv)};
      };
      l.pre = load(prefix + "input_layernorm.weight", {H});
      l.post = load(prefix + "post_attention_layernorm.weight", {H});
      l.qnorm = load(prefix + "self_attn.q_norm.weight", {D});
      l.knorm = load(prefix + "self_attn.k_norm.weight", {D});
      l.attention = conv("attention_conv");
      l.mlp = conv("mlp_conv");
      l.qkv = projection_group(prefix, {{"self_attn.q_proj.weight", Q, l.q}, {"self_attn.k_proj.weight", KV, l.k},
                                        {"self_attn.v_proj.weight", KV, l.v}}, shared_nvfp4 && nvfp4);
      l.gate_up = projection_group(prefix, {{"mlp.gate_proj.weight", I, l.gate}, {"mlp.up_proj.weight", I, l.up}},
                                   shared_nvfp4 && (nvfp4 || hybrid));
      l.o = linear(prefix + "self_attn.o_proj.weight", H, Q, true, ShardMode::ColSlice);
      l.down = linear(prefix + "mlp.down_proj.weight", H, I, true, ShardMode::ColSlice);
      if (fused_proj) {
        if (!l.qkv.rows) l.qkv = concatenate_rows({&l.q, &l.k, &l.v});
        if (!l.gate_up.rows) l.gate_up = concatenate_rows({&l.gate, &l.up});
        if (l.qkv.rows && !qkv) qkv = allocate(Block * l.qkv.rows);
        if (l.gate_up.rows && !gate_up) gate_up = allocate(Block * l.gate_up.rows);
        if (l.qkv.packed.codes) fp4_width = std::max(fp4_width, l.qkv.rows);
        if (l.gate_up.packed.codes) fp4_width = std::max(fp4_width, l.gate_up.rows);
      }
      separate_gate_up |= !l.gate_up.rows;
      l.keys = allocate(W * kv_dim);
      l.values = allocate(W * kv_dim);
    }
    if (fc.fp8.w && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FUSED_COMMIT"))
      pack_commit_weights();
    ctx = allocate(CommitBatch * H);
    commit_k = allocate(CommitBatch * kv_dim);
    commit_v = allocate(CommitBatch * kv_dim);
    x = allocate(Block * H);
    normed = allocate(Block * H);
    convolved = allocate(Block * H);
    coeff = allocate(Block * Coefficients);
    q = allocate(Block * q_dim);
    key = allocate(Block * kv_dim);
    value = allocate(Block * kv_dim);
    block_key = allocate(Block * kv_dim);
    attention = allocate(Block * q_dim);
    attention_partial = allocate<float>(Block * q_heads * (gqa ? GqaSplits : MaxSplits) * (D + 2));
    // projection holds q_proj ([Block, q_dim]) as well as o_proj/down_proj ([Block, H]).
    projection = allocate(Block * std::max(q_dim, H));
    gate = allocate(Block * i_dim);
    if (separate_gate_up) up = allocate(Block * i_dim);
    if (tp_size == 2) partial_f32 = allocate<float>(Block * H);
    fp4_scratch = (nvfp4 || hybrid) && !direct_nvfp4 ? allocate<float>(Block * fp4_width) : nullptr;
    if (tp_rank == 0) {
      projected = allocate(Proposals * Rank);
      if (!fused_selector || !dump_dir.empty())
        lattice = allocate<float>(Proposals * draft::DFLASH2_SUPPORT * draft::DFLASH2_SUPPORT);
      tokens = allocate<int>(Proposals);
      confidence = allocate<float>(Proposals);
      temperature = allocate<float>(1);
      seed = allocate<std::uint64_t>(1);
      support.ids = allocate<int>(Proposals * draft::DFLASH2_SUPPORT);
      support.probs = allocate<float>(Proposals * draft::DFLASH2_SUPPORT);
      support.picked = allocate<int>(Proposals);
    }
  }

  template <typename T>
  void dump(const char* name, const T* values, std::size_t count, bool append = false) {
    std::vector<T> data(count);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), values, count * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::ofstream file(dump_dir / name, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!file.write(reinterpret_cast<const char*>(data.data()), count * sizeof(T)))
      throw std::runtime_error("Could not write DFlash2 fixture");
  }

  void linear(const Bf* input, int n, const Linear& w, Bf* out) {
    if (w.fp8.w && n == Block) {
      kernels::dense::dflash2_fp8(input, w.fp8, out, s);
    } else if (w.bf16) {
      gemm.run(input, n, w.bf16, w.rows, w.cols, out, s);
    } else {
      for (int first = 0; first < n; first += Block) {
        const int rows = std::min(Block, n - first);
        if (direct_nvfp4) {
          head::project_nvfp4_bf16(input + first * w.cols, rows, w.cols, w.packed, out + first * w.rows, s);
          continue;
        }
        head::project_nvfp4(input + first * w.cols, rows, w.cols, w.packed, fp4_scratch, s);
        const int elements = rows * w.rows;
        convert<<<(elements + Threads - 1) / Threads, Threads, 0, s>>>(
            fp4_scratch, out + first * w.rows, elements);
      }
    }
  }

  void linear_f32(const Bf* input, const Linear& w, float* out) {
    if (w.fp8.w) {
      kernels::dense::dflash2_fp8_f32(input, w.fp8, out, s);
    } else if (w.packed.codes) {
      head::project_nvfp4(input, Block, w.cols, w.packed, out, s);
    } else {
      gemm.run(input, Block, w.bf16, w.rows, w.cols, projection, s);
      widen<<<(Block * w.rows + Threads - 1) / Threads, Threads, 0, s>>>(projection, out, Block * w.rows);
    }
  }

  void hidden_norm_rows(const Bf* input, const Bf* weight, int rows, Bf* out) {
    if (fast_kernels)
      normalize_hidden<<<rows, Threads, 0, s>>>(input, weight, out);
    else
      normalize<<<rows, Threads, 0, s>>>(input, weight, H, 1, -1, out, 0);
  }

  void head_norm_rows(const Bf* input, const Bf* weight, int rows, int heads, int pos,
                      Bf* out, int ring = 0, const int* position = nullptr) {
    if (fast_kernels)
      normalize_head<<<rows * heads, Warp, 0, s>>>(input, weight, heads, pos, out, ring, position);
    else
      normalize<<<rows * heads, Threads, 0, s>>>(input, weight, D, heads, pos, out, ring, position);
  }

  void project_and_store_commit(int rows, int start, const int* device_start, const int* accepted, Bf* old) {
    kernels::dense::dflash2_fp8(ctx, all_commit_kv, all_commit_kv_out, s);
    const dim3 grid(rows * kv_heads, LayerCount);
    if (fast_kernels)
      store_commit_all_fast<true><<<grid, Warp, 0, s>>>(all_commit_kv_out, commit_rings, kv_heads,
                                                       start, device_start, accepted, old);
    else
      store_commit_all_fast<false><<<grid, Threads, 0, s>>>(all_commit_kv_out, commit_rings, kv_heads,
                                                          start, device_start, accepted, old);
  }

  void commit(const Bf* taps, int n, int start, bool decode) {
    if (start != length || n < 0)
      throw std::invalid_argument("DFlash2 commit must append to the committed context");
    if (n == 0) return;
    if (!dump_dir.empty() && !dump_written) dump("taps.bf16", taps, std::size_t(n) * 4 * H, start != 0);
    profile.used = 0;
    profile.pending_commit = decode && profile.enabled;
    if (profile.pending_commit) profile.begin(DraftProfile::Commit);
    const bool decode_fp8 = padded_taps && decode && n <= Block;
    if (decode_fp8 && n < Block) {
      CUDA_CHECK(cudaMemcpyAsync(padded_taps, taps, n * 4 * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemsetAsync(padded_taps + n * 4 * H, 0, (Block - n) * 4 * H * sizeof(Bf), s));
    }
    // Any earlier rows in an oversized commit are outside the resulting ring.
    for (int first = std::max(0, n - W); first < n; first += CommitBatch) {
      const int count = std::min(CommitBatch, n - first);
      const int pos = start + first;
      const int projected_rows = decode_fp8 ? Block : count;
      if (decode_fp8) {
        kernels::dense::dflash2_fp8(n == Block ? taps : padded_taps, fc.fp8, ctx, s);
      } else {
        gemm.run(taps + std::size_t(first) * 4 * H, count, fc.bf16, H, 4 * H, ctx, s);
      }
      hidden_norm_rows(ctx, hidden_norm, projected_rows, ctx);
      if (decode_fp8 && all_commit_kv.w) {
        project_and_store_commit(count, pos, nullptr, nullptr, nullptr);
        continue;
      }
      for (const auto& l : layers) {
        linear(ctx, projected_rows, l.k, commit_k);
        linear(ctx, projected_rows, l.v, commit_v);
        head_norm_rows(commit_k, l.knorm, count, kv_heads, pos, l.keys, W);
        const int slot = pos % W;
        const int contiguous = std::min(count, W - slot);
        CUDA_CHECK(cudaMemcpyAsync(l.values + slot * kv_dim, commit_v, contiguous * kv_dim * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        if (contiguous < count)
          CUDA_CHECK(cudaMemcpyAsync(l.values, commit_v + contiguous * kv_dim,
                                     (count - contiguous) * kv_dim * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
      }
    }
    CUDA_CHECK(cudaGetLastError());
    length += n;
    if (decode) profile.end();
  }

  Bf* undo_keys(int layer) const { return undo + layer * 2 * Block * kv_dim; }
  Bf* undo_values(int layer) const { return undo_keys(layer) + Block * kv_dim; }

  void record_commit(int rows) {
    if (fc.fp8.w)
      kernels::dense::dflash2_fp8(commit_taps, fc.fp8, ctx, s);
    else
      gemm.run(commit_taps, rows, fc.bf16, H, 4 * H, ctx, s);
    hidden_norm_rows(ctx, hidden_norm, rows, ctx);
    if (all_commit_kv.w) {
      project_and_store_commit(rows, 0, device_position, round.accepted, undo);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    for (int i = 0; i < int(layers.size()); ++i) {
      const auto& l = layers[i];
      linear(ctx, rows, l.k, commit_k);
      linear(ctx, rows, l.v, commit_v);
      if (fast_kernels) {
        store_commit<true><<<rows * kv_heads, Warp, 0, s>>>(commit_k, commit_v, {l.keys, l.values, l.knorm}, kv_heads,
            device_position, round.accepted, undo_keys(i), undo_values(i));
      } else {
        store_commit<false><<<rows * kv_heads, Threads, 0, s>>>(commit_k, commit_v, {l.keys, l.values, l.knorm}, kv_heads,
            device_position, round.accepted, undo_keys(i), undo_values(i));
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }

  void bind_round(const draft::RoundInputs& inputs) {
    if (commit_graph) {
      cudaGraphExecDestroy(commit_graph);
      commit_graph = nullptr;
    }
    round = inputs;
    if (!commit_taps) commit_taps = padded_taps ? padded_taps : allocate(Block * 4 * H);
    if (!undo) undo = allocate(layers.size() * 2 * Block * kv_dim);

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaGraphCreate(&graph, 0));
    struct GraphOwner {
      cudaGraph_t graph;
      ~GraphOwner() { cudaGraphDestroy(graph); }
    } owner{graph};
    auto capture = [&](cudaGraph_t body, int rows) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
      try {
        record_commit(rows);
      } catch (...) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(s, &failed);
        throw;
      }
      cudaGraph_t captured = nullptr;
      CUDA_CHECK(cudaStreamEndCapture(s, &captured));
    };
    if (fc.fp8.w) {
      capture(graph, Block);
    } else {
      // BF16 cuBLASLt plans are specific to M. Select the same plan the host
      // commit uses for the actual accepted count.
      cudaGraphConditionalHandle handle;
      CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
      cudaKernelNodeParams select{};
      auto* accepted = round.accepted;
      void* args[] = {&accepted, &handle};
      select.func = reinterpret_cast<void*>(select_commit_count);
      select.gridDim = dim3(1);
      select.blockDim = dim3(1);
      select.kernelParams = args;
      cudaGraphNode_t select_node = nullptr;
      CUDA_CHECK(cudaGraphAddKernelNode(&select_node, graph, nullptr, 0, &select));
      cudaGraphNodeParams branch{};
      branch.type = cudaGraphNodeTypeConditional;
      branch.conditional.handle = handle;
      branch.conditional.type = cudaGraphCondTypeSwitch;
      branch.conditional.size = Block;
      cudaGraphNode_t switch_node = nullptr;
      CUDA_CHECK(cudaGraphAddNode(&switch_node, graph, &select_node, nullptr, 1, &branch));
      for (int i = 0; i < Block; ++i) capture(branch.conditional.phGraph_out[i], i + 1);
    }
    CUDA_CHECK(cudaGraphInstantiate(&commit_graph, graph, 0));
    CUDA_CHECK(cudaGraphUpload(commit_graph, s));
  }

  void bind_embeddings(const Bf* weight, const float* norm) {
    if (embed || !weight || !norm)
      throw std::invalid_argument("DFlash2 requires target embeddings");
    embed = weight;
    embed_norm = norm;
    if (!fused_embed) {
      embeddings = allocate(Block * H);
      embed_output = allocate<float>(Block * H);
    }
    ids = allocate<int64_t>(Block);
    anchor_dev = allocate<int>(1);
  }

  void prepare(const Conv& conv) {
    linear(normed, Block, conv.projection, coeff);
    convolution<<<dim3((H + Threads - 1) / Threads, Block), Threads, 0, s>>>(
        normed, coeff, conv.base, 0, convolved, false);
  }

  void residual(const Conv& conv) {
    convolution<<<dim3((H + Threads - 1) / Threads, Block), Threads, 0, s>>>(
        projection, coeff, conv.base, 1, x, true);
  }

  bool fuse_residual_norm() const { return fast_kernels && tp_size == 1; }

  void residual_and_norm(const Conv& conv, const Bf* weight) {
    residual_conv_and_norm<<<Block, Threads, 0, s>>>(projection, coeff, conv.base, weight, x, normed);
  }

  template <bool Fused>
  void run_swiglu(const Bf* gate_src, const Bf* up_src) {
    if (fast_kernels) {
      const int width = i_dim / VectorWidth;
      const int blocks = (Block * width + SwigluThreads - 1) / SwigluThreads;
      swiglu_fast<Fused><<<blocks, SwigluThreads, 0, s>>>(gate_src, up_src, width, gate);
    } else {
      swiglu<Fused><<<Block * i_dim / Threads, Threads, 0, s>>>(gate_src, up_src, i_dim, gate);
    }
  }

  template <int LocalQHeads, int LocalKVHeads>
  void run_attention(const DraftLayer& l, int splits, const int* position, bool may_be_short) {
    if (!splits || may_be_short) {
      if (fast_kernels) {
        gqa_attention_short<LocalQHeads, LocalKVHeads>
            <<<dim3(LocalKVHeads, GqaRows / GqaShortRows), Threads, 0, s>>>(
            q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
      } else {
        attend<LocalQHeads, LocalKVHeads><<<Block * LocalQHeads, Threads, 0, s>>>(
            q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
      }
    }
    if (!splits) return;
    if (gqa) {
      const int tiles = (std::min(length, W - 1) + Block + GqaTile - 1) / GqaTile;
      const int grid_tiles = position ? GqaSplits : tiles;
      gqa_attention<LocalQHeads, LocalKVHeads><<<dim3(LocalKVHeads, grid_tiles), Threads, 0, s>>>(
          q, l.keys, l.values, block_key, value, length, attention_partial, position);
      merge_attention<GqaSplits, GqaTile><<<Block * LocalQHeads, Threads, 0, s>>>(
          attention_partial, tiles, attention, position);
    } else {
      attend_split<LocalQHeads, LocalKVHeads><<<dim3(Block * LocalQHeads, splits), Threads, 0, s>>>(
          q, l.keys, l.values, block_key, value, length, attention_partial, position);
      merge_attention<MaxSplits, AttentionTile><<<Block * LocalQHeads, Threads, 0, s>>>(
          attention_partial, splits, attention, position);
    }
  }

  void layer_attn_partial(int idx, int splits, const int* position, bool to_f32,
                          bool may_be_short = false, bool pre_normalized = false) {
    const auto& l = layers[idx];
    profile.begin(DraftProfile::Conv);
    if (!pre_normalized) hidden_norm_rows(x, l.pre, Block, normed);
    prepare(l.attention);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.qkv.rows) {
      linear(convolved, Block, l.qkv, qkv);
      const int heads = Block * (q_heads + 2 * kv_heads);
      if (fast_kernels) {
        normalize_qkv_fast<<<heads, Warp, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value);
      } else {
        normalize_qkv<<<heads, Threads, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value);
      }
    } else {
      linear(convolved, Block, l.q, projection);
      head_norm_rows(projection, l.qnorm, Block, q_heads, length, q, 0, position);
      linear(convolved, Block, l.k, key);
      head_norm_rows(key, l.knorm, Block, kv_heads, length, block_key, 0, position);
      linear(convolved, Block, l.v, value);
    }
    profile.end();
    profile.begin(DraftProfile::Attention);
    if (tp_size == 2) run_attention<QHeads / 2, KVHeads / 2>(l, splits, position, may_be_short);
    else run_attention<QHeads, KVHeads>(l, splits, position, may_be_short);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (to_f32) linear_f32(attention, l.o, partial_f32);
    else linear(attention, Block, l.o, projection);
    profile.end();
  }

  void layer_mlp_partial(int idx, bool to_f32) {
    const auto& l = layers[idx];
    profile.begin(DraftProfile::Conv);
    if (fuse_residual_norm()) {
      residual_and_norm(l.attention, l.post);
    } else {
      residual(l.attention);
      hidden_norm_rows(x, l.post, Block, normed);
    }
    prepare(l.mlp);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.gate_up.rows) {
      linear(convolved, Block, l.gate_up, gate_up);
      run_swiglu<true>(gate_up, gate_up + i_dim);
    } else {
      linear(convolved, Block, l.gate, gate);
      linear(convolved, Block, l.up, up);
      run_swiglu<false>(gate, up);
    }
    if (to_f32) linear_f32(gate, l.down, partial_f32);
    else linear(gate, Block, l.down, projection);
    profile.end();
  }

  void layer_mlp_epilogue(int idx, const Bf* next_norm = nullptr) {
    profile.begin(DraftProfile::Conv);
    if (next_norm) residual_and_norm(layers[idx].mlp, next_norm);
    else residual(layers[idx].mlp);
    profile.end();
  }

  void reduce_partial(unsigned op, bool to_f32) {
    if (tp) {
      profile.begin(DraftProfile::Comm);
      if (to_f32) {
        tp->allreduce_f32(partial_f32, Block * H, TpSchedule::Proposal, op, s);
        convert<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(partial_f32, projection, Block * H);
      } else {
        tp->allreduce_bf16(projection, Block * H, TpSchedule::Proposal, op, s);
      }
      profile.end();
    } else if (to_f32) {
      convert<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(partial_f32, projection, Block * H);
    }
  }

  void project_head(const Bf* hidden) {
    const auto matrix = draft_head.matrix();
    if (small_head) {
      head::project_nvfp4_topk16_small(hidden, Proposals, H, matrix, draft_head.token_ids(),
                                     top_values, top_ids, top_workspace, s);
      return;
    }
    if (fused_head) {
      // The batch head ranks raw FP32 dots. The legacy path keeps its BF16-rounded logits.
      batch::head_topk16_nvfp4(hidden, H, matrix, Proposals, top_workspace, top_values, top_ids, s);
      return;
    }
    head::project_nvfp4(hidden, Proposals, H, matrix, unary, s);
    kernels::draft::topk_candidates(unary, Proposals, matrix.rows, draft_head.token_ids(),
                                    pool_values, pool_ids, top_workspace, s);
    best16<<<Proposals, Threads, 0, s>>>(pool_values, pool_ids, top_values, top_ids);
  }

  float draft_temperature(float target_temp) const {
    if (!(target_temp > 0.f)) return 0.f;
    if (selector_temp == 1.f) return target_temp;
    return std::clamp(target_temp * selector_temp, std::numeric_limits<float>::min(),
                      std::numeric_limits<float>::max());
  }

  const int* select(const int* candidates, const float* logits, const int* anchor, bool proposal) {
    linear(normed + H, Proposals, selector, projected);
    const auto* temp = proposal ? temperature : nullptr;
    if (fused_selector && dump_dir.empty()) {
      draft::dflash2_fused_selector(candidates, logits, projected, pred, succ, anchor, tokens,
                                    confidence, cumulative, temp, seed, support, s, edge_scale);
    } else {
      draft::dflash2_lattice_selector(candidates, logits, projected, pred, succ, anchor, lattice, tokens,
                                      confidence, cumulative, temp, seed, support, s, edge_scale);
    }
    return tokens;
  }

  const Bf* forward(const Bf* embeds, const int* position = nullptr, int splits = -1,
                    bool may_be_short = false, bool first_pre_normalized = false) {
    if (splits < 0) splits = attention_splits(length);
    const bool to_f32 = tp_size == 2 && shard_fp32;
    const bool fuse_norm = fuse_residual_norm();
    if (embeds != x)
      CUDA_CHECK(cudaMemcpyAsync(x, embeds, Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
    for (int i = 0; i < int(layers.size()); ++i) {
      layer_attn_partial(i, splits, position, to_f32, may_be_short, i == 0 ? first_pre_normalized : fuse_norm);
      if (tp_size == 2) reduce_partial(1u + 2u * i, to_f32);
      layer_mlp_partial(i, to_f32);
      if (tp_size == 2) reduce_partial(2u + 2u * i, to_f32);
      const Bf* next_norm = nullptr;
      if (fuse_norm) next_norm = i + 1 < int(layers.size()) ? layers[i + 1].pre : final_norm;
      layer_mlp_epilogue(i, next_norm);
    }
    if (!fuse_norm) {
      profile.begin(DraftProfile::Embedding);
      hidden_norm_rows(x, final_norm, Block, normed);
      profile.end();
    }
    CUDA_CHECK(cudaGetLastError());
    return normed + H;
  }
};

namespace {
constexpr int HeadCandidates = Proposals * 16;

__global__ void pack_head_candidates(const float* values, const int* ids, int offset, head::Candidate* out) {
  const int i = threadIdx.x;
  out[i] = {values[i], ids[i] + offset};
}

__global__ void merge_head_candidates(const head::Candidate* gathered, int* ids, float* values) {
  const int row = threadIdx.x;
  const auto* first = gathered + row * 16;
  const auto* second = first + HeadCandidates;
  int a = 0, b = 0;
  for (int i = 0; i < 16; ++i) {
    const auto x = first[a], y = second[b];
    const bool pick_first = x.val > y.val || (x.val == y.val && x.global_id < y.global_id);
    const auto candidate = pick_first ? first[a++] : second[b++];
    ids[row * 16 + i] = candidate.global_id;
    values[row * 16 + i] = candidate.val;
  }
}
}  // namespace

struct DFlash2Head::Impl {
  TpRuntime& tp;
  kernels::draft::DFlash2DraftHead draft_head;
  cudaStream_t stream;
  bool fused, small;
  DeviceBuffer hidden{Proposals * H * sizeof(Bf)};
  DeviceBuffer logits, pool_values, pool_ids;
  DeviceBuffer top_values{HeadCandidates * sizeof(float)}, top_ids{HeadCandidates * sizeof(int)};
  DeviceBuffer local{HeadCandidates * sizeof(head::Candidate)}, gathered{2 * local.bytes};
  DeviceBuffer workspace;

  Impl(TpRuntime& tp_in, head::Nvfp4Matrix matrix, cudaStream_t s)
      : tp(tp_in), draft_head(matrix, s), stream(s) {
    const char* dump = std::getenv("INKLING_DFLASH2_DUMP");
    // Opt-in only: batch head_topk16_nvfp4 uses TM=32 MMA tiles (+0.88 ms slower at M=7 solo than GEMV).
    fused = batch_head_requested() && (!dump || !*dump) && !draft_head.token_ids();
    small = small_head_enabled();
    const int rows = draft_head.matrix().rows;
    if (fused) {
      workspace = DeviceBuffer(batch::head_topk16_nvfp4_workspace_bytes(Proposals, rows));
    } else if (small) {
      workspace = DeviceBuffer(head::nvfp4_topk16_small_workspace(Proposals, rows));
    } else {
      logits = DeviceBuffer(std::size_t(Proposals) * rows * sizeof(float));
      pool_values = DeviceBuffer(Proposals * draft::CANDIDATES * sizeof(float));
      pool_ids = DeviceBuffer(Proposals * draft::CANDIDATES * sizeof(int));
      workspace = DeviceBuffer(draft::topk_workspace_bytes(Proposals, rows));
      CUDA_CHECK(cudaMemsetAsync(workspace.p, 0, workspace.bytes, stream));
    }
  }
};

DFlash2Head::DFlash2Head(TpRuntime& tp, head::Nvfp4Matrix matrix, cudaStream_t stream) {
  if (!matrix.codes || !matrix.scales)
    throw std::invalid_argument("DFlash2 sharded head requires --head-nvfp4");
  impl_ = std::make_unique<Impl>(tp, matrix, stream);
}
DFlash2Head::~DFlash2Head() = default;

void DFlash2Head::run(const Bf* hidden, bool replicated, bool run_merge) {
  auto& d = *impl_;
  auto* input = const_cast<Bf*>(hidden);
  if (!replicated) {
    if (!input) input = static_cast<Bf*>(d.hidden.p);
    d.tp.exchange_draft_head(input, d.hidden.bytes, nullptr, d.stream);
  } else if (!input) {
    throw std::invalid_argument("DFlash2Head::run(replicated=true) requires hidden");
  }
  auto* logits = static_cast<float*>(d.logits.p);
  auto* pool_values = static_cast<float*>(d.pool_values.p);
  auto* pool_ids = static_cast<int*>(d.pool_ids.p);
  auto* values = static_cast<float*>(d.top_values.p);
  auto* ids = static_cast<int*>(d.top_ids.p);
  const auto matrix = d.draft_head.matrix();
  if (d.fused) {
    batch::head_topk16_nvfp4(input, H, matrix, Proposals, d.workspace.p, values, ids, d.stream);
  } else if (d.small) {
    head::project_nvfp4_topk16_small(input, Proposals, H, matrix, d.draft_head.token_ids(),
                                   values, ids, d.workspace.p, d.stream);
  } else {
    head::project_nvfp4(input, Proposals, H, matrix, logits, d.stream);
    draft::topk_candidates(logits, Proposals, matrix.rows, d.draft_head.token_ids(),
                            pool_values, pool_ids, d.workspace.p, d.stream);
    best16<<<Proposals, Threads, 0, d.stream>>>(pool_values, pool_ids, values, ids);
  }
  // The fused head and mapped shortlists already return global token IDs.
  pack_head_candidates<<<1, HeadCandidates, 0, d.stream>>>(
      values, ids, d.fused || d.small || d.draft_head.token_ids() ? 0 : matrix.v_begin,
      static_cast<head::Candidate*>(d.local.p));
  d.tp.exchange_draft_head(d.local.p, d.local.bytes, d.gathered.p, d.stream);
  if (replicated ? run_merge : (hidden != nullptr))
    merge_head_candidates<<<1, Proposals, 0, d.stream>>>(
        static_cast<const head::Candidate*>(d.gathered.p), ids, values);
  CUDA_CHECK(cudaGetLastError());
}

const int* DFlash2Head::ids() const { return static_cast<const int*>(impl_->top_ids.p); }
const float* DFlash2Head::values() const { return static_cast<const float*>(impl_->top_values.p); }

DFlash2::DFlash2(const std::filesystem::path& path, cudaStream_t stream, bool nvfp4,
                 TpRuntime* tp, int tp_size, int tp_rank)
    : impl_(std::make_unique<Impl>(path, stream, nvfp4, tp, tp_size, tp_rank)) {}
DFlash2::~DFlash2() = default;

bool DFlash2::is_sharded() const { return impl_->tp != nullptr; }
int DFlash2::tp_size() const { return impl_->tp_size; }
int DFlash2::tp_rank() const { return impl_->tp_rank; }

void DFlash2::bind_head(head::Nvfp4Matrix matrix, const Bf* embed, const float* embed_norm) {
  auto& d = *impl_;
  if (matrix.v_begin || matrix.rows < kernels::draft::CANDIDATES ||
      matrix.rows > Vocabulary || !matrix.codes || !matrix.scales)
    throw std::invalid_argument("DFlash2 requires the complete NVFP4 target head");
  d.bind_embeddings(embed, embed_norm);
  d.target_head = matrix;
  // Oracle dumps use full-vocabulary tensors with token IDs as row indices.
  d.draft_head = kernels::draft::DFlash2DraftHead(matrix, d.s, d.dump_dir.empty());
  const int rows = d.draft_head.matrix().rows;
  // Opt-in only: batch head_topk16_nvfp4 uses TM=32 MMA tiles (+0.88 ms slower at M=7 solo than GEMV).
  d.fused_head = batch_head_requested() && !d.draft_head.token_ids() && d.dump_dir.empty();
  d.small_head = small_head_enabled();
  d.top_values = d.allocate<float>(HeadCandidates);
  d.top_ids = d.allocate<int>(HeadCandidates);
  if (d.fused_head) {
    d.top_workspace = d.allocate<std::byte>(batch::head_topk16_nvfp4_workspace_bytes(Proposals, rows));
  } else if (d.small_head) {
    d.top_workspace = d.allocate<std::byte>(head::nvfp4_topk16_small_workspace(Proposals, rows));
  } else {
    d.unary = d.allocate<float>(Proposals * rows);
    d.pool_values = d.allocate<float>(Proposals * draft::CANDIDATES);
    d.pool_ids = d.allocate<int>(Proposals * draft::CANDIDATES);
    const auto bytes = draft::topk_workspace_bytes(Proposals, rows);
    d.top_workspace = d.allocate<std::byte>(bytes);
    CUDA_CHECK(cudaMemsetAsync(d.top_workspace, 0, bytes, d.s));
  }
}

void DFlash2::bind_sharded_head(DFlash2Head& head, const Bf* embed, const float* embed_norm) {
  auto& d = *impl_;
  if (!d.dump_dir.empty())
    throw std::invalid_argument("DFlash2 oracle dump requires the full head");
  d.sharded_head = &head;
  d.bind_embeddings(embed, embed_norm);
}

void DFlash2::bind_backbone_only(const Bf* embed, const float* embed_norm) {
  impl_->bind_embeddings(embed, embed_norm);
}

void DFlash2::warmup() {
  auto& d = *impl_;
  if (!d.device_position) return;  // Proposal dumps use the uncaptured path.

  DeviceBuffer taps(std::size_t(CommitBatch) * 4 * H * sizeof(Bf));
  CUDA_CHECK(cudaMemsetAsync(taps.p, 0, taps.bytes, d.s));
  d.commit(static_cast<const Bf*>(taps.p), 1, 0, false);
  propose(0, 0.f, 0, true);  // Initialize the kernels before capturing.
  d.profile.used = 0;
  propose(0, 0.f, 0, true);

  // Capture one graph for each split count. GQA has a single split graph.
  for (int length = AttentionTile - Block + 1; length < W; length += AttentionTile) {
    d.commit(static_cast<const Bf*>(taps.p), length - d.length, d.length, false);
    propose(0, 0.f, 0, true);
    if (length == AttentionTile - Block + 1 && supports_device_loop() &&
        enabled_by_default("INGINE_DFLASH2_DEVICE_LOOP")) {
      launch_proposal(AttentionTile, true);
    }
    if (d.gqa) break;
  }
  // When sharded (d.tp != nullptr), sharded_head runs inside every captured graph in lockstep.
  // When unsharded, rank 1 performs a single startup head exchange to match this call.
  if (d.sharded_head && !d.tp) propose_sharded_head(d.normed + H, false);
  CUDA_CHECK(cudaStreamSynchronize(d.s));
  reset();
}

const int* DFlash2::propose(int anchor) {
  return propose(anchor, 0.f, 0);
}

const int* DFlash2::propose(int anchor, float temperature, std::uint64_t seed) {
  return propose(anchor, temperature, seed, false);
}

const int* DFlash2::propose(int anchor, float temperature, std::uint64_t seed, bool warming_up) {
  auto& d = *impl_;
  const int vocab_limit = d.target_head.codes ? d.target_head.rows : Vocabulary;
  if (!d.embed || anchor < 0 || anchor >= vocab_limit)
    throw std::invalid_argument("Invalid DFlash2 anchor or missing target head");
  // Reserve a consistent commit span for every graph, including the initial proposal.
  if (d.profile.enabled && d.profile.used == 0) {
    d.profile.begin(DraftProfile::Commit);
    d.profile.end();
  }
  const float draft_temp = d.draft_temperature(temperature);
  input_ids<<<1, Block, 0, d.s>>>(d.ids, d.anchor_dev, anchor, d.device_position, d.length,
                                 d.temperature, draft_temp, d.seed, seed);
  launch_proposal(d.length);
  const bool in_graph_sharded_head = d.sharded_head && d.tp != nullptr;
  const auto* hidden = d.normed + H;
  if (d.sharded_head && !in_graph_sharded_head && !warming_up) propose_sharded_head(hidden, false);
  if (!warming_up) d.profile.finish(d.length);
  const auto* tokens = d.tokens;
  if (!d.dump_dir.empty() && !d.dump_written && d.proposal_round++ == d.dump_round) {
    const auto elements = std::size_t(d.target_head.rows) * H;
    d.dump("head_codes.u8", d.target_head.codes, elements / 2);
    d.dump("head_scales.u8", d.target_head.scales, elements / 16);
    const float scale = d.target_head.outer_scale;
    std::ofstream scale_file(d.dump_dir / "head_scale.f32", std::ios::binary);
    if (!scale_file.write(reinterpret_cast<const char*>(&scale), sizeof(scale)))
      throw std::runtime_error("Could not write DFlash2 head scale");
    d.dump("embeddings.bf16", d.embeddings, Block * H);
    d.dump("hidden.bf16", hidden, Proposals * H);
    d.dump("unary.f32", d.unary, Proposals * d.target_head.rows);
    d.dump("top.i32", d.top_ids, Proposals * 16);
    d.dump("anchor.i32", d.anchor_dev, 1);
    d.dump("tokens.i32", tokens, Proposals);
    const int rows = std::min(d.length, W);
    const int first_slot = (d.length - rows) % W;
    const int contiguous = std::min(rows, W - first_slot);
    if (rows) {
      for (std::size_t i = 0; i < d.layers.size(); ++i) {
        const auto& layer = d.layers[i];
        for (const auto& [name, data] : {std::pair{"keys", layer.keys}, {"values", layer.values}}) {
          const auto file = std::string(name) + "-" + std::to_string(i) + ".bf16";
          d.dump(file.c_str(), data + first_slot * d.kv_dim, contiguous * d.kv_dim);
          if (contiguous < rows)
            d.dump(file.c_str(), data, (rows - contiguous) * d.kv_dim, true);
        }
      }
    }
    d.dump_written = true;
  }
  return tokens;
}

void DFlash2::launch_proposal(int max_position, bool may_be_short) {
  auto& d = *impl_;
  const bool in_graph_sharded_head = d.sharded_head && d.tp != nullptr;
  const int splits = Impl::attention_splits(max_position);
  auto launch = [&](const int* position) {
    d.profile.begin(DraftProfile::Embedding);
    if (d.fused_embed) {
      embed_and_pre_norm<<<Block, Threads, 0, d.s>>>(d.ids, d.embed, d.embed_norm, d.layers.front().pre, d.x, d.normed);
    } else {
      kernels::dense::embed(d.ids, Block, d.embed, d.embed_norm, d.embed_output, false, d.s);
      convert<<<Block * H / Threads, Threads, 0, d.s>>>(d.embed_output, d.embeddings, Block * H);
    }
    d.profile.end();
    const auto* hidden = d.forward(d.fused_embed ? d.x : d.embeddings, position, splits, may_be_short, d.fused_embed);
    if (in_graph_sharded_head) {
      // Replicated hidden state across both ranks: skip hidden broadcast and capture the sharded
      // head + candidate allgather (+ rank-0 selector) right inside the CUDA graph.
      propose_sharded_head(hidden, true);
      return;
    }
    if (d.sharded_head || !d.target_head.codes) return;
    d.profile.begin(DraftProfile::Head);
    d.project_head(hidden);
    d.profile.end();
    d.profile.begin(DraftProfile::Selector);
    d.select(d.top_ids, d.top_values, d.anchor_dev, true);
    d.profile.end();
  };
  if (d.device_position && d.warmed) {
    const int graph_index = may_be_short ? MaxSplits + 1 : (d.gqa && splits ? 1 : splits);
    auto& graph = d.graphs[graph_index];
    if (!graph) {
      d.profile.capturing = true;
      CUDA_CHECK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
      try {
        launch(d.device_position);
      } catch (...) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(d.s, &failed);
        if (failed) cudaGraphDestroy(failed);
        throw;
      }
      d.profile.capturing = false;
      d.graph_profile_spans[graph_index] = d.profile.used;
      cudaGraph_t captured = nullptr;
      CUDA_CHECK(cudaStreamEndCapture(d.s, &captured));
      const auto status = cudaGraphInstantiate(&graph, captured, 0);
      cudaGraphDestroy(captured);
      CUDA_CHECK(status);
    }
    d.profile.used = d.graph_profile_spans[graph_index];
    CUDA_CHECK(cudaGraphLaunch(graph, d.s));
  } else {
    launch(d.device_position);
    d.warmed = true;
  }
}

bool DFlash2::supports_device_loop() const {
  const auto& d = *impl_;
  return d.tp_size == 1 && d.target_head.codes && d.device_position && !d.profile.enabled;
}

const int* DFlash2::tokens_device() const { return impl_->tokens; }

void DFlash2::bind_round(const draft::RoundInputs& round) {
  if (!supports_device_loop() || round.nwidths < 1 || round.nwidths > Block ||
      !round.m || !round.accepted || !round.next_greedy)
    throw std::invalid_argument("DFlash2 requires solo verify inputs to bind a device round");
  for (int i = 0; i < round.nwidths; ++i)
    if (!round.taps[i]) throw std::invalid_argument("DFlash2 device round is missing verify taps");
  impl_->bind_round(round);
}

bool DFlash2::advance(int position, bool propose_next, float temperature, std::uint64_t seed) {
  auto& d = *impl_;
  if (!d.commit_graph || d.length != position)
    throw std::logic_error("DFlash2 device round is unbound or out of sequence");
  stage_commit<<<Block, Threads, 0, d.s>>>(d.round, d.commit_taps, position, d.device_position);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaGraphLaunch(d.commit_graph, d.s));
  if (!propose_next) return false;

  const int earliest = position + 1, latest = position + Block;
  // A proposal crossing the short attention cutoff captures both paths.
  // Their device guards select the attention path at the actual position.
  const bool may_be_short = !Impl::attention_splits(earliest) && Impl::attention_splits(latest);
  const float draft_temp = d.draft_temperature(temperature);
  input_ids<<<1, Block, 0, d.s>>>(d.ids, d.anchor_dev, 0, d.device_position, position,
                                 d.temperature, draft_temp, d.seed, seed, d.round.next_greedy, d.round.accepted);
  launch_proposal(latest, may_be_short);
  return true;
}

void DFlash2::advanced(int count) { impl_->length += count; }

void DFlash2::trim_advance(const Bf* taps, int position, int kept, int committed) {
  auto& d = *impl_;
  // Restore the wrapped slots before replaying the shorter commit. Replaying
  // also preserves the width-specific BF16 projection used by host verify.
  if (position + committed > W) {
    for (int i = 0; i < int(d.layers.size()); ++i) {
      const auto& l = d.layers[i];
      undo_commit<<<committed, Threads, 0, d.s>>>(l.keys, l.values, d.undo_keys(i), d.undo_values(i), position, d.kv_dim);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  d.length = position;
  d.commit(taps, kept, position, true);
}

void DFlash2::propose_sharded_head(const Bf* hidden, bool replicated) {
  auto& d = *impl_;
  d.profile.begin(DraftProfile::Head);
  d.sharded_head->run(hidden, replicated, d.tp_rank == 0);
  d.profile.end();
  if (d.tp_rank == 0) {
    d.profile.begin(DraftProfile::Selector);
    d.select(d.sharded_head->ids(), d.sharded_head->values(), d.anchor_dev, true);
    d.profile.end();
  }
}

const float* DFlash2::confidence() const { return impl_->confidence; }
const std::int32_t* DFlash2::candidate_ids() const {
  return impl_->sharded_head ? impl_->sharded_head->ids() : impl_->top_ids;
}
bool DFlash2::cumulative_confidence() const { return impl_->cumulative; }
const std::int32_t* DFlash2::support_ids() const { return impl_->support.ids; }
const float* DFlash2::support_probs() const { return impl_->support.probs; }
const std::int32_t* DFlash2::support_picked() const { return impl_->support.picked; }

int batch_dflash2_max_ctx(int fallback, TpRuntime* tp, cudaStream_t stream) {
  int limit = fallback;
  const bool root = !tp || tp->layout.tp_rank == 0;
  if (root) {
    if (const char* env = std::getenv("INGINE_BATCH_DFLASH2_MAX_CTX"); env && *env) {
      const std::string_view value(env);
      const auto end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, limit);
      if (parsed.ec != std::errc{} || parsed.ptr != end || limit < 0) limit = -1;
    }
  }
  if (tp) {
    // Batch subsets determine the collective schedule. Use rank 0's limit on both ranks.
    DeviceBuffer device(sizeof(limit));
    if (root)
      CUDA_CHECK(cudaMemcpyAsync(device.p, &limit, sizeof(limit), cudaMemcpyHostToDevice, stream));
    tp->broadcast_proposal(device.p, sizeof(limit), stream);
    CUDA_CHECK(cudaMemcpyAsync(&limit, device.p, sizeof(limit), cudaMemcpyDeviceToHost, stream));
    tp->wait(stream);
  }
  if (limit < 0) throw std::invalid_argument("INGINE_BATCH_DFLASH2_MAX_CTX must be a nonnegative integer");
  return limit;
}

bool dflash2_full_head() {
  const char* value = std::getenv("INKLING_DFLASH2_FULL_HEAD");
  return value && std::string_view(value) == "1";
}

bool dflash2_shard_backbone() {
  const char* value = std::getenv("INKLING_DFLASH2_SHARD_BACKBONE");
  return !value || std::string_view(value) != "0";
}

bool dflash2_gqa(int tp_size) {
  const char* value = std::getenv("INKLING_DFLASH2_GQA");
  if (value) return std::string_view(value) != "0";
  // Auto-enable on high-SM single-GPU hosts (TP=1); keep TP>1 explicit so heterogeneous
  // ranks never compute mismatched rendezvous schedules from local SM counts.
  if (tp_size > 1) return false;
  int device = 0, sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return sms >= 96;
}

bool dflash2_shard_fp32() {
  const char* value = std::getenv("INKLING_DFLASH2_SHARD_FP32");
  return value && std::string_view(value) == "1";
}

void DFlash2::reset() {
  impl_->length = 0;
  impl_->proposal_round = 0;
  impl_->profile.reset();
}

int DFlash2::length() const { return impl_->length; }

std::size_t DFlash2::checkpoint_bytes() const {
  return 2 * impl_->layers.size() * impl_->ring_bytes();
}

void DFlash2::save_checkpoint(void* dst) {
  auto& d = *impl_;
  auto* buffer = static_cast<std::byte*>(dst);
  const std::size_t bytes = d.ring_bytes();
  for (const auto& layer : d.layers) {
    CUDA_CHECK(cudaMemcpyAsync(buffer, layer.keys, bytes, cudaMemcpyDeviceToDevice, d.s));
    CUDA_CHECK(cudaMemcpyAsync(buffer + bytes, layer.values, bytes, cudaMemcpyDeviceToDevice, d.s));
    buffer += 2 * bytes;
  }
  checkpoint_length_ = d.length;
}

void DFlash2::adopt_checkpoint(int len) {
  if (len < 0) throw std::invalid_argument("DFlash2 checkpoint length must be nonnegative");
  checkpoint_length_ = len;
}

void DFlash2::restore_checkpoint(const void* src, int len) {
  if (len < 0 || len != checkpoint_length_)
    throw std::invalid_argument("DFlash2 checkpoint length does not match the last save");
  auto& d = *impl_;
  auto* buffer = static_cast<const std::byte*>(src);
  const std::size_t bytes = d.ring_bytes();
  for (const auto& layer : d.layers) {
    CUDA_CHECK(cudaMemcpyAsync(layer.keys, buffer, bytes, cudaMemcpyDeviceToDevice, d.s));
    CUDA_CHECK(cudaMemcpyAsync(layer.values, buffer + bytes, bytes, cudaMemcpyDeviceToDevice, d.s));
    buffer += 2 * bytes;
  }
  d.length = len;
  d.proposal_round = 0;
  d.profile.used = 0;
  d.profile.pending_commit = false;
}

void DFlash2::commit(const Bf* taps, int n, int start, bool decode) {
  impl_->commit(taps, n, start, decode);
}

const Bf* DFlash2::forward(const Bf* embeddings) { return impl_->forward(embeddings); }

const int* DFlash2::select(const int* candidates, const float* unary, const int* anchor) {
  return impl_->select(candidates, unary, anchor, false);
}

const Bf* DFlash2::forward_pair(DFlash2& rank0, DFlash2& rank1, const Bf* embeddings,
                                bool fp32_reduce) {
  auto& d0 = *rank0.impl_;
  auto& d1 = *rank1.impl_;
  if (d0.tp_size != 2 || d0.tp_rank != 0 || d1.tp_size != 2 || d1.tp_rank != 1)
    throw std::invalid_argument("forward_pair requires rank0 (tp_size=2, rank=0) and rank1 (tp_size=2, rank=1)");
  if (d0.s != d1.s || d0.length != d1.length)
    throw std::invalid_argument("forward_pair requires matching stream and committed length");
  const cudaStream_t s = d0.s;
  const int splits = Impl::attention_splits(d0.length);
  CUDA_CHECK(cudaMemcpyAsync(d0.x, embeddings, Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(d1.x, embeddings, Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
  for (int i = 0; i < int(d0.layers.size()); ++i) {
    d0.layer_attn_partial(i, splits, nullptr, fp32_reduce);
    d1.layer_attn_partial(i, splits, nullptr, fp32_reduce);
    if (fp32_reduce)
      sum_f32_pair_to_bf16<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(
          d0.partial_f32, d1.partial_f32, d0.projection, d1.projection, Block * H);
    else
      sum_bf16_pair<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(
          d0.projection, d1.projection, d0.projection, d1.projection, Block * H);
    d0.layer_mlp_partial(i, fp32_reduce);
    d1.layer_mlp_partial(i, fp32_reduce);
    if (fp32_reduce)
      sum_f32_pair_to_bf16<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(
          d0.partial_f32, d1.partial_f32, d0.projection, d1.projection, Block * H);
    else
      sum_bf16_pair<<<(Block * H + Threads - 1) / Threads, Threads, 0, s>>>(
          d0.projection, d1.projection, d0.projection, d1.projection, Block * H);
    d0.layer_mlp_epilogue(i);
    d1.layer_mlp_epilogue(i);

  }
  d0.hidden_norm_rows(d0.x, d0.final_norm, Block, d0.normed);
  d1.hidden_norm_rows(d1.x, d1.final_norm, Block, d1.normed);
  CUDA_CHECK(cudaGetLastError());
  return d0.normed + H;
}

const int* DFlash2::propose_pair(DFlash2& rank0, DFlash2& rank1, int anchor, bool fp32_reduce) {
  auto& d0 = *rank0.impl_;
  if (d0.tp_size != 2 || !d0.embed || !d0.target_head.codes || anchor < 0 || anchor >= d0.target_head.rows)
    throw std::invalid_argument("propose_pair requires rank0 with full bound head and valid anchor");
  input_ids<<<1, Block, 0, d0.s>>>(d0.ids, d0.anchor_dev, anchor, nullptr, d0.length, nullptr, 0.f, nullptr, 0);
  kernels::dense::embed(d0.ids, Block, d0.embed, d0.embed_norm, d0.embed_output, false, d0.s);
  convert<<<Block * H / Threads, Threads, 0, d0.s>>>(d0.embed_output, d0.embeddings, Block * H);
  const auto* hidden = forward_pair(rank0, rank1, d0.embeddings, fp32_reduce);
  d0.project_head(hidden);
  return rank0.select(d0.top_ids, d0.top_values, d0.anchor_dev);
}

}  // namespace ingine::model
