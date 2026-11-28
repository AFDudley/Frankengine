// Prefill MoE against FP64 oracles: router top-8 and weights, expert-sorted pair lists and tiles, grouped
// gate/up and down GEMMs over NVFP4 and MXFP8 experts (decoded as model.decode_experts), slot-ordered combine.
// Only the first kAlloc experts hold weights; the router bias steers every token to them (several tiles per
// expert, partial tiles).
#include "kernels/prefill/prefill.h"
#include "prefill/prefill_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ingine::test;
using namespace ingine::test::prefill;
namespace pk = ingine::kernels::prefill;

namespace {

constexpr int H = 2304, I = 1152, E = 128, TOPK = 8;
constexpr int kAlloc = 10;
constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

struct Mat {  // one expert-stacked matrix [kAlloc, rows, cols] in checkpoint encoding
  int fmt, rows, cols;
  std::vector<uint8_t> codes, scales;
  std::vector<float> factor;
  std::vector<float> dec;  // decoded BF16 values [kAlloc, rows, cols]
  float value(int e, int r, int k) const { return dec[(size_t(e) * rows + r) * cols + k]; }
  void decode() {
    float e4[256];
    for (int c = 0; c < 256; ++c) e4[c] = e4m3_to_float(uint8_t(c));
    dec.resize(size_t(kAlloc) * rows * cols);
    for (int e = 0; e < kAlloc; ++e)
      for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k) {
          float v;
          if (fmt == 0) {
            const uint8_t b = codes[(size_t(e) * rows + r) * (cols / 2) + k / 2];
            const float s = e4[scales[(size_t(e) * rows + r) * (cols / 16) + k / 16]];
            v = rbf((kE2M1[(k & 1) ? b >> 4 : b & 0xf] * s) * factor[e]);
          } else {
            const float c = e4[codes[(size_t(e) * rows + r) * cols + k]];
            const int s = scales[(size_t(e) * rows + r) * (cols / 32) + k / 32];
            v = rbf(c * std::ldexp(1.f, s - 127));
          }
          dec[(size_t(e) * rows + r) * cols + k] = v;
        }
  }
};

Mat make_mat(Rng& rng, int fmt, int rows, int cols) {
  Mat m{fmt, rows, cols, {}, {}, {}, {}};
  if (fmt == 0) {
    m.codes.resize(size_t(kAlloc) * rows * cols / 2);
    for (auto& b : m.codes) b = uint8_t(rng.next());
    m.scales.resize(size_t(kAlloc) * rows * cols / 16);
    for (auto& s : m.scales) s = uint8_t(((5 + rng.next() % 4) << 3) | (rng.next() & 7));  // 2^-2 .. 2^2
    m.factor.resize(E, 0.f);
    for (int e = 0; e < kAlloc; ++e) m.factor[e] = float(rng.uniform(0.01, 0.03));
  } else {
    m.codes.resize(size_t(kAlloc) * rows * cols);
    for (auto& b : m.codes) b = uint8_t((rng.next() & 0x80) | ((1 + rng.next() % 9) << 3) | (rng.next() & 7));
    m.scales.resize(size_t(kAlloc) * rows * cols / 32);
    for (auto& s : m.scales) s = uint8_t(127 - 6 + int(rng.uniform(0, 3)));
  }
  m.decode();
  return m;
}

double act_ref(double g, double u) {
  g = rbf(g), u = rbf(u);
  return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
}

// Compare the scatter against the materialized down and ordered combine from the same backend.
bool check_scatter(const pk::MoeExperts& ex, const __nv_bfloat16* input, int T, const pk::MoeWork& wk,
                   const DeviceArray<float>& weights, const std::vector<float>& wts,
                   const std::vector<uint16_t>& down, DeviceArray<uint16_t>& out) {
  const auto reference = out.download();
  DeviceArray<float> acc(size_t(T) * H);
  INGINE_TEST_CUDA(cudaMemset(acc.get(), 0xff, acc.count * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(out.get(), 0xff, out.count * sizeof(uint16_t)));
  pk::moe_down_combine(ex, input, T, wk, weights.get(), acc.get(),
                       reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  const auto combined = out.download();
  const auto sums = acc.download();
  size_t bad = 0;
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < H; ++c) {
      const size_t i = size_t(t) * H + c;
      double exact = 0, magnitude = 0;
      for (int k = 0; k < TOPK; ++k) {
        const int dst = t * TOPK + k;
        const float product = bf16_val(down[size_t(dst) * H + c]) * wts[dst];
        exact += product;
        magnitude += std::fabs(product);
      }
      // Seven FP32 adds in any order. Near zero cancellation can span several BF16 ULPs.
      const double limit = TOPK * 0.5 * std::numeric_limits<float>::epsilon() * magnitude;
      const float expected = bf16_val(reference[i]);
      const bool adjacent = std::signbit(sums[i]) == std::signbit(expected) &&
                            std::abs(int(combined[i]) - int(reference[i])) <= 1;
      if (!(std::fabs(sums[i] - exact) <= limit) || combined[i] != bf16_bits(sums[i]) ||
          (!adjacent && !(std::fabs(sums[i] - expected) <= 1e-4f))) ++bad;
    }
  }
  std::printf("%s scatter down + combine: %zu / %zu outside tolerance\n",
              bad ? "FAIL" : "PASS", bad, reference.size());
  return bad == 0;
}

bool run(Rng& rng, int fmt, int T) {
  std::printf("-- %s, T=%d\n", fmt == 0 ? "NVFP4" : "MXFP8", T);
  const Mat w13 = make_mat(rng, fmt, 2 * I, H), w2 = make_mat(rng, fmt, H, I);
  std::vector<float> logits(size_t(T) * E), bias(E);
  for (auto& x : logits) x = float(rng.normal() * 2);
  for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
  std::vector<uint16_t> x(size_t(T) * H);
  for (auto& v : x) v = bf16_bits(float(rng.normal()));

  DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(T) * TOPK);
  DeviceArray<int> d_idx(size_t(T) * TOPK), counts(E), cursors(E), tiles_n(1), pair_token(size_t(T) * TOPK),
      pair_dst(size_t(T) * TOPK);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
  DeviceArray<float> f13(fmt == 0 ? w13.factor : std::vector<float>(1)), f2(fmt == 0 ? w2.factor : std::vector<float>(1));
  DeviceArray<uint16_t> d_x(x), act(size_t(T) * TOPK * I), down(size_t(T) * TOPK * H), out(size_t(T) * H);
  pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get()};
  wk.cursors = cursors.get();
  pk::MoeExperts ex{fmt, c13.get(), s13.get(), fmt == 0 ? f13.get() : nullptr, c2.get(), s2.get(),
                    fmt == 0 ? f2.get() : nullptr};

  pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
  pk::moe_route(d_idx.get(), T, wk, nullptr);
  pk::moe_gate_up(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                  reinterpret_cast<__nv_bfloat16*>(act.get()), nullptr);
  pk::moe_down(ex, reinterpret_cast<const __nv_bfloat16*>(act.get()), T, wk,
               reinterpret_cast<__nv_bfloat16*>(down.get()), nullptr);
  pk::moe_combine(reinterpret_cast<const __nv_bfloat16*>(down.get()), d_wts.get(), T,
                  reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  bool ok = true;

  // router
  const auto idx = d_idx.download();
  const auto wts = d_wts.download();
  {
    size_t bad = 0;
    double max_rel = 0;
    for (int t = 0; t < T; ++t) {
      std::vector<int> order(E);
      std::iota(order.begin(), order.end(), 0);
      std::vector<double> s(E);
      for (int e = 0; e < E; ++e) s[e] = 1 / (1 + std::exp(-double(logits[size_t(t) * E + e])));
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
      double sum = 0;
      for (int k = 0; k < TOPK; ++k) sum += s[order[k]];
      for (int k = 0; k < TOPK; ++k) {
        bad += idx[size_t(t) * TOPK + k] != order[k];
        const double ref = s[order[k]] / (sum + 1e-20) * 8;
        max_rel = std::max(max_rel, std::fabs(wts[size_t(t) * TOPK + k] - ref) / ref);
      }
    }
    const bool pass = bad == 0 && max_rel < 1e-5;
    std::printf("%s topk: %zu index mismatches, max rel weight error %.2e\n", pass ? "PASS" : "FAIL", bad, max_rel);
    ok &= pass;
  }
  // routing
  const auto ptok = pair_token.download();
  const auto pdst = pair_dst.download();
  {
    const int nt = tiles_n.download()[0];
    const auto tl = tiles.download();
    std::vector<int> seen(size_t(T) * TOPK, 0);
    size_t bad = 0;
    int covered = 0;
    for (int i = 0; i < nt; ++i) {
      const int4 tile = tl[i];
      covered += tile.z;
      bad += tile.z <= 0 || tile.z > pk::moe_tile_rows(T);
      for (int r = 0; r < tile.z; ++r) {
        const int pp = tile.y + r, dst = pdst[pp];
        bad += dst / TOPK != ptok[pp] || idx[dst] != tile.x;
        ++seen[dst];
      }
    }
    for (int v : seen) bad += v != 1;
    bad += covered != T * TOPK;
    std::printf("%s route: %d tiles, %zu inconsistencies\n", bad ? "FAIL" : "PASS", nt, bad);
    ok &= bad == 0;
  }
  // gate/up and down on a subset of tokens; each stage from the GPU's input to it
  const auto act_g = act.download();
  const auto down_g = down.download();
  std::vector<int> pos_of(size_t(T) * TOPK);
  for (int pp = 0; pp < T * TOPK; ++pp) pos_of[pdst[pp]] = pp;
  {
    // allowances: FP32 accumulation (1e-6 of the sum of |terms|) and, for gate/up, a flip of the BF16 rounding of
    // g or u propagated through the activation; then one BF16 rounding of the output (rel 4e-3)
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, abs_a, abs_d;
    auto act_raw = [](double g, double u) {
      return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
    };
    // Bound the CPU dot-product oracle for long chunks and include the last token.
    const int step = T >= 2048 ? 63 : 7;
    for (int sample = 0; sample <= (T - 1 + step - 1) / step; ++sample) {
      const int t = std::min(sample * step, T - 1);
      for (int k = 0; k < TOPK; ++k) {
        const int dst = t * TOPK + k, e = idx[dst], pp = pos_of[dst];
        for (int i = 0; i < I; i += 5) {
          double g = 0, u = 0, sg = 0, su = 0;
          for (int c = 0; c < H; ++c) {
            const double xv = bf16_val(x[size_t(t) * H + c]);
            const double tg = w13.value(e, 2 * i, c) * xv, tu = w13.value(e, 2 * i + 1, c) * xv;
            g += tg, u += tu, sg += std::fabs(tg), su += std::fabs(tu);
          }
          const double a = act_ref(g, u);
          const double gr = rbf(g), ur = rbf(u);
          const double dg = 1e-6 * sg + std::ldexp(std::fabs(gr), -7), du = 1e-6 * su + std::ldexp(std::fabs(ur), -7);
          abs_a.push_back(std::max(std::fabs(act_raw(gr + dg, ur) - a), std::fabs(act_raw(gr - dg, ur) - a)) +
                          std::max(std::fabs(act_raw(gr, ur + du) - a), std::fabs(act_raw(gr, ur - du) - a)) + 1e-30);
          ref_a.push_back(a);
          got_a.push_back(bf16_val(act_g[size_t(pp) * I + i]));
        }
        for (int n = 0; n < H; n += 9) {
          double acc = 0, s = 0;
          for (int c = 0; c < I; ++c) {
            const double term = w2.value(e, n, c) * double(bf16_val(act_g[size_t(pp) * I + c]));
            acc += term, s += std::fabs(term);
          }
          ref_d.push_back(acc);
          abs_d.push_back(1e-6 * s);
          got_d.push_back(bf16_val(down_g[size_t(dst) * H + n]));
        }
      }
    }
    ok &= check_close("gate_up", got_a, ref_a, 4e-3, abs_a);
    ok &= check_close("down", got_d, ref_d, 4e-3, abs_d);
  }
  {
    const auto out_g = out.download();
    std::vector<float> got;
    std::vector<double> ref;
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < H; ++c) {
        float acc = 0.f;
        for (int k = 0; k < TOPK; ++k) {
          const float p = bf16_val(down_g[(size_t(t) * TOPK + k) * H + c]) * wts[size_t(t) * TOPK + k];
          acc = k == 0 ? p : acc + p;
        }
        ref.push_back(rbf(acc));
        got.push_back(bf16_val(out_g[size_t(t) * H + c]));
      }
    ok &= check_close("combine (exact)", got, ref, 0.0, 0.0);
  }
  // Compare against the materialized path on the same device (including native
  // activation quantization), independently of the looser FP64 weight oracle.
  if (T >= 700) {
    ok &= check_scatter(ex, reinterpret_cast<const __nv_bfloat16*>(act.get()), T, wk, d_wts, wts, down_g, out);
    const size_t pairs = size_t(T) * TOPK;
    DeviceArray<uint8_t> codes(pairs * I), scales(pairs * (I / 16));
    DeviceArray<float> factors(pairs);
    wk.a_codes = codes.get();
    wk.a_scales = scales.get();
    wk.a_factors = factors.get();
    auto* xbf = reinterpret_cast<__nv_bfloat16*>(d_x.get());
    auto* abf = reinterpret_cast<__nv_bfloat16*>(act.get());
    auto* dbf = reinterpret_cast<__nv_bfloat16*>(down.get());
    auto* obf = reinterpret_cast<__nv_bfloat16*>(out.get());
    pk::moe_gate_up(ex, xbf, T, wk, abf, nullptr);
    pk::moe_down(ex, abf, T, wk, dbf, nullptr);
    pk::moe_combine(dbf, d_wts.get(), T, obf, nullptr);
    const auto materialized = down.download();
    if (T == 2053) {
      // Recompute a second-half row and a partial-tile tail as independent one-token GEMMs.
      // This catches an indexing error shared by the fused and materialized large-tile kernels.
      const auto tile_list = tiles.download();
      const auto end = tile_list.begin() + tiles_n.download()[0];
      const int tm = pk::moe_tile_rows(T);
      const auto full = std::find_if(tile_list.begin(), end, [tm](int4 tile) { return tile.z == tm; });
      const auto tail = std::find_if(tile_list.begin(), end, [tm](int4 tile) { return tile.z < tm; });
      if (full == end || tail == end) return false;
      DeviceArray<int> one_idx(TOPK), one_counts(E), one_nt(1), one_token(TOPK), one_dst(TOPK);
      DeviceArray<int4> one_tiles(pk::moe_tiles_capacity(1));
      DeviceArray<float> one_wts(TOPK);
      DeviceArray<uint16_t> one_act(TOPK * I), one_down(TOPK * H);
      pk::MoeWork one{one_counts.get(), one_nt.get(), one_tiles.get(), one_token.get(), one_dst.get(),
                      wk.a_codes, wk.a_scales, wk.a_factors};
      for (int pair : {full->y + tm / 2, tail->y + tail->z - 1}) {
        const int t = ptok[pair];
        INGINE_TEST_CUDA(cudaMemset(one_counts.get(), 0, E * sizeof(int)));
        pk::moe_topk(d_logits.get() + size_t(t) * E, d_bias.get(), 1, one_idx.get(), one_wts.get(),
                     one_counts.get(), nullptr);
        pk::moe_route(one_idx.get(), 1, one, nullptr);
        auto* a = reinterpret_cast<__nv_bfloat16*>(one_act.get());
        pk::moe_gate_up(ex, xbf + size_t(t) * H, 1, one, a, nullptr);
        pk::moe_down(ex, a, 1, one, reinterpret_cast<__nv_bfloat16*>(one_down.get()), nullptr);
        const auto ids = one_idx.download();
        const auto result = one_down.download();
        const bool match = std::equal(ids.begin(), ids.end(), idx.begin() + size_t(t) * TOPK) &&
            std::equal(result.begin(), result.end(), materialized.begin() + size_t(t) * TOPK * H);
        std::printf("%s one-token reference for routed token %d\n", match ? "PASS" : "FAIL", t);
        ok &= match;
      }
    }
    const auto* input = pk::moe_gate_up_for_down(ex, xbf, T, wk, abf, nullptr);
    ok &= check_scatter(ex, input, T, wk, d_wts, wts, materialized, out);

    // Treat the prefix of the random weight storage as a compact TP shard.
    // Compare FP32 partials before either wire format narrows or reduces them.
    if (fmt == 1 || T >= 2048) {
      ex.inter = I / 2;
      DeviceArray<float> partial_down(pairs * H);
      pk::moe_gate_up(ex, xbf, T, wk, abf, nullptr);
      pk::moe_down_partial(ex, abf, T, wk, partial_down.get(), nullptr);
      const auto expected = partial_down.download();
      const auto expected_codes = codes.download();
      const auto expected_scales = scales.download();
      INGINE_TEST_CUDA(cudaMemset(codes.get(), 0xa5, codes.count));
      INGINE_TEST_CUDA(cudaMemset(scales.get(), 0xa5, scales.count));
      input = pk::moe_gate_up_for_down(ex, xbf, T, wk, abf, nullptr);
      const char* fuse = std::getenv("INGINE_PREFILL_FUSED_ACT_QUANT");
      const char* mma = std::getenv("INGINE_PREFILL_MMA");
      const bool native_mx = !mma || (std::strcmp(mma, "bf16") != 0 && std::strcmp(mma, "nvfp4") != 0);
      const bool expect_packed = fmt == 1 && native_mx && (!fuse || !*fuse || std::strtol(fuse, nullptr, 10) != 0);
      ok &= (input == nullptr) == expect_packed;
      if (!input) {
        const auto got_codes = codes.download();
        const auto got_scales = scales.download();
        const int blocks = ex.inter / 32, stride = (blocks + 3) / 4 * 4;
        bool packed = std::equal(expected_codes.begin(), expected_codes.begin() + pairs * ex.inter, got_codes.begin());
        for (size_t row = 0; row < pairs; ++row)
          packed &= std::memcmp(expected_scales.data() + row * stride, got_scales.data() + row * stride, blocks) == 0;
        std::printf("%s TP shard MXFP8 codes and active scales\n", packed ? "PASS" : "FAIL");
        ok &= packed;
      }
      INGINE_TEST_CUDA(cudaMemset(partial_down.get(), 0xff, partial_down.count * sizeof(float)));
      pk::moe_down_partial(ex, input, T, wk, partial_down.get(), nullptr);
      const auto got = partial_down.download();
      const bool exact = std::memcmp(expected.data(), got.data(), expected.size() * sizeof(float)) == 0;
      std::printf("%s TP shard down (all FP32 bits)\n", exact ? "PASS" : "FAIL");
      ok &= exact;
    }
  }
  return ok;
}

// Route a partial final CTA with both a hot expert and many small expert runs.
bool check_route(int T) {
  const int pairs = T * TOPK;
  std::vector<int> idx(pairs), counts(E);
  for (int p = 0; p < pairs; ++p) {
    const int slot = p % TOPK;
    const int expert = slot == 0 ? 0 : 1 + ((p / TOPK + slot) % (E - 1));
    idx[p] = expert;
    ++counts[expert];
  }
  DeviceArray<int> d_idx(idx), d_counts(counts), cursors(E), nt(1), tokens(pairs), dst(pairs);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  pk::MoeWork w{d_counts.get(), nt.get(), tiles.get(), tokens.get(), dst.get()};
  for (bool parallel : {false, true}) {
    w.cursors = parallel ? cursors.get() : nullptr;
    pk::moe_route(d_idx.get(), T, w, nullptr);
    const auto pt = tokens.download(), pd = dst.download();
    const auto list = tiles.download();
    const int length = nt.download()[0];
    if (length < 1 || size_t(length) > list.size()) return false;
    std::vector<int> hits(pairs);
    for (int j = 0; j < length; ++j) {
      const auto tile = list[j];
      if (tile.z <= 0 || tile.z > pk::moe_tile_rows(T) || tile.y < 0 || tile.y > pairs - tile.z) return false;
      for (int i = tile.y; i < tile.y + tile.z; ++i) {
        const int p = pd[i];
        if (p < 0 || p >= pairs || pt[i] != p / TOPK || idx[p] != tile.x || ++hits[p] != 1) return false;
      }
    }
    if (std::count(hits.begin(), hits.end(), 1) != pairs) return false;
  }
  return true;
}

bool rejects_null_activation() {
  const pk::MoeWork scratchless{};
  for (int fmt : {0, 1}) {
    pk::MoeExperts ex{};
    ex.fmt = fmt;
    try {
      pk::moe_down(ex, nullptr, 1, scratchless, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
    try {
      pk::moe_down_combine(ex, nullptr, 1, scratchless, nullptr, nullptr, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
    ex.inter = I / 2;
    try {
      pk::moe_down_partial(ex, nullptr, 1, scratchless, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
  }
  return true;
}

}  // namespace

int main() {
  INGINE_CHECK(rejects_null_activation());
  std::puts("PASS scratchless down rejects null activations");
  if (skip_without_gpu()) return kSkip;
  Rng rng(77);
  bool ok = check_route(1) && check_route(8191);
  std::printf("%s T=1 and multi-CTA routing\n", ok ? "PASS" : "FAIL");
  ok &= run(rng, 0, 200);
  ok &= run(rng, 1, 200);
  ok &= run(rng, 0, 9);
  ok &= run(rng, 0, 700);  // 128-row tiles (T > 512)
  ok &= run(rng, 1, 700);
  ok &= run(rng, 0, 2053);  // native 256x64 and scratchless BF16 split across grid.y
  ok &= run(rng, 1, 2053);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
