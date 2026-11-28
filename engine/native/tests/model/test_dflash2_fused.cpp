#include "common/test_util.h"
#include "common/scoped_env.h"
#include "core/arena.h"
#include "ingine/generator.h"
#include "kernels/batch/dense.h"
#include "kernels/draft/dflash2_selector.h"
#include "kernels/draft/draft.h"
#include "kernels/head/nvfp4_head.h"
#include "model/dflash2.h"
#include "model/tp_layout.h"

#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>

namespace {
using namespace ingine;
using namespace ingine::model;
using namespace ingine::test;
namespace kb = kernels::batch;
namespace kd = kernels::draft;
namespace kh = kernels::head;
using Bf = __nv_bfloat16;
constexpr int H = HIDDEN, G = DFlash2::block - 1, S = kd::DFLASH2_SUPPORT;
constexpr int HeadRows = kd::CANDIDATES;
constexpr int LongPrompt = 123, DecodeRows = 3;

template <class T>
std::vector<T> copy_device(const void* device, int count, cudaStream_t stream) {
  std::vector<T> host(count);
  INGINE_TEST_CUDA(cudaMemcpyAsync(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  return host;
}

struct Inputs {
  DeviceBuffer codes{HeadRows * H / 2}, scales{HeadRows * H / 16};
  DeviceBuffer embed{std::size_t(DFlash2::mask_token + 1) * H * sizeof(Bf)}, norms{H * sizeof(float)};
  DeviceBuffer embeddings{DFlash2::block * H * sizeof(Bf)};
  DeviceBuffer taps{(LongPrompt + DFlash2::block) * 4 * H * sizeof(Bf)};
  kh::Nvfp4Matrix head;

  explicit Inputs(cudaStream_t stream) {
    // Each nonzero dot has one term, so the raw and BF16-rounded heads
    // have the same ordering and scores. Each group contains an exact tie.
    Rng rng(92);
    std::vector<Bf> head_weights(HeadRows * H, float_to_bf16(0.f));
    for (int i = 0; i < S; ++i) {
      head_weights[(101 + i) * H] = float_to_bf16(1.f);
      head_weights[(301 + i) * H] = float_to_bf16(-1.f);
    }
    DeviceBuffer weights(head_weights.size() * sizeof(Bf));
    weights.copy_from_host(head_weights.data(), weights.bytes);
    auto* packed = static_cast<std::uint8_t*>(codes.p);
    auto* packed_scales = static_cast<std::uint8_t*>(scales.p);
    const float scale = kh::nvfp4_outer_scale(static_cast<const Bf*>(weights.p), head_weights.size(), stream);
    kh::nvfp4_pack_rows(static_cast<const Bf*>(weights.p), HeadRows, scale, packed, packed_scales, stream);
    head = {packed, packed_scales, scale, HeadRows, 0};
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));

    std::vector<Bf> rows(DFlash2::block * H);
    for (auto& x : rows) x = float_to_bf16(float(rng.uniform(-0.3, 0.3)));
    embeddings.copy_from_host(rows.data(), embeddings.bytes);
    embed.copy_from_host(rows.data(), 3 * H * sizeof(Bf));
    embed.copy_from_host(rows.data() + 3 * H, H * sizeof(Bf), std::size_t(DFlash2::mask_token) * H * sizeof(Bf));
    std::vector<float> norm(H);
    for (int i = 0; i < H; ++i) norm[i] = 0.7f + (i % 37) * 0.013f;
    norms.copy_from_host(norm.data(), norms.bytes);
    std::vector<Bf> context(taps.bytes / sizeof(Bf));
    for (auto& x : context) x = float_to_bf16(float(rng.uniform(-0.12, 0.12)));
    taps.copy_from_host(context.data(), taps.bytes);
  }
};

void sharded_head_offset(const Inputs& in, cudaStream_t stream) {
  auto shard = in.head;
  shard.v_begin = 100029;
  DeviceBuffer workspace(kb::head_topk16_nvfp4_workspace_bytes(G, shard.rows));
  DeviceBuffer values(G * S * sizeof(float)), ids(G * S * sizeof(int));
  kb::head_topk16_nvfp4(static_cast<const Bf*>(in.embeddings.p), H, shard, G, workspace.p,
                        static_cast<float*>(values.p), static_cast<int*>(ids.p), stream);
  const auto top_ids = copy_device<int>(ids.p, G * S, stream);
  const auto top_values = copy_device<float>(values.p, G * S, stream);
  const auto inputs = copy_device<Bf>(in.embeddings.p, G * H, stream);
  for (int row = 0; row < G; ++row) {
    const float x = bf16_to_float(inputs[row * H]);
    const int first = x > 0.f ? 101 : x < 0.f ? 301 : 0;
    for (int j = 0; j < S; ++j) {
      INGINE_CHECK(top_ids[row * S + j] == shard.v_begin + first + j);
      INGINE_CHECK(top_values[row * S + j] == std::abs(x));
    }
  }
}

// Exercise local sharded ranking and the selector without requiring a second
// process for the candidate all-gather.
void sharded_selector_parity(DFlash2& draft, const Inputs& in, cudaStream_t stream) {
  auto shard = in.head;
  shard.v_begin = 100029;
  const std::size_t ws_bytes = std::max(kh::nvfp4_topk16_small_workspace(G, shard.rows),
                                        kd::topk_workspace_bytes(G, shard.rows));
  DeviceBuffer workspace(ws_bytes), unary(G * shard.rows * sizeof(float));
  DeviceBuffer values(G * S * sizeof(float)), ids(G * S * sizeof(int)), anchor(sizeof(int));
  DeviceBuffer pool_values(G * kd::CANDIDATES * sizeof(float)), pool_ids(G * kd::CANDIDATES * sizeof(int));
  const int anchor_id = 1;
  anchor.copy_from_host(&anchor_id, sizeof(anchor_id));
  const auto* hidden = draft.forward(static_cast<const Bf*>(in.embeddings.p));
  kh::project_nvfp4(hidden, G, H, shard, static_cast<float*>(unary.p), stream);
  INGINE_TEST_CUDA(cudaMemsetAsync(workspace.p, 0, workspace.bytes, stream));
  kd::topk_candidates(static_cast<const float*>(unary.p), G, shard.rows, nullptr,
                      static_cast<float*>(pool_values.p), static_cast<int*>(pool_ids.p), workspace.p, stream);
  const auto legacy_values = copy_device<float>(pool_values.p, G * kd::CANDIDATES, stream);
  const auto legacy_ids = copy_device<int>(pool_ids.p, G * kd::CANDIDATES, stream);
  std::vector<int> order(kd::CANDIDATES), want_ids(G * S);
  std::vector<float> want_values(G * S);
  for (int m = 0; m < G; ++m) {
    const int start = m * kd::CANDIDATES;
    std::iota(order.begin(), order.end(), start);
    std::partial_sort(order.begin(), order.begin() + S, order.end(), [&](int a, int b) {
      return legacy_values[a] != legacy_values[b] ? legacy_values[a] > legacy_values[b]
                                                  : legacy_ids[a] < legacy_ids[b];
    });
    for (int k = 0; k < S; ++k) {
      want_ids[m * S + k] = legacy_ids[order[k]] + shard.v_begin;
      want_values[m * S + k] = legacy_values[order[k]];
    }
  }
  ids.copy_from_host(want_ids.data(), ids.bytes);
  values.copy_from_host(want_values.data(), values.bytes);
  auto select = [&] {
    return copy_device<int>(draft.select(static_cast<const int*>(ids.p), static_cast<const float*>(values.p),
                                          static_cast<const int*>(anchor.p)), G, stream);
  };
  const auto legacy_proposals = select();
  const auto legacy_conf = copy_device<float>(draft.confidence(), G, stream);
  kh::project_nvfp4_topk16_small(hidden, G, H, shard, nullptr, static_cast<float*>(values.p),
                                 static_cast<int*>(ids.p), workspace.p, stream);
  INGINE_CHECK(copy_device<int>(ids.p, G * S, stream) == want_ids);
  const auto got_values = copy_device<float>(values.p, G * S, stream);
  for (int i = 0; i < G * S; ++i)
    INGINE_CHECK(std::bit_cast<std::uint32_t>(got_values[i]) == std::bit_cast<std::uint32_t>(want_values[i]));
  INGINE_CHECK(select() == legacy_proposals);
  INGINE_CHECK(copy_device<float>(draft.confidence(), G, stream) == legacy_conf);
}

void wrapped_advance_parity(DFlash2& draft, const Inputs& in, cudaStream_t stream) {
  constexpr int Position = 2047, Width = DFlash2::block;
  constexpr int Next = 2;
  constexpr float Temperature = 0.83f;
  constexpr std::uint64_t Seed = 97;
  const auto* taps = static_cast<const Bf*>(in.taps.p);
  draft.reset();
  for (int start = 0; start < Position;) {
    const int count = std::min(LongPrompt, Position - start);
    draft.commit(taps, count, start);
    start += count;
  }
  DeviceBuffer prefix(draft.checkpoint_bytes()), ring(draft.checkpoint_bytes());
  draft.save_checkpoint(prefix.p);
  draft.commit(taps, DecodeRows, Position, true);
  const auto want = copy_device<int>(draft.propose(Next, Temperature, Seed), G, stream);
  const auto want_conf = copy_device<float>(draft.confidence(), G, stream);
  draft.save_checkpoint(ring.p);
  const auto want_ring = copy_device<std::uint16_t>(ring.p, ring.bytes / sizeof(std::uint16_t), stream);
  draft.adopt_checkpoint(Position);
  draft.restore_checkpoint(prefix.p, Position);

  DeviceBuffer control(3 * sizeof(int));
  const auto* args = static_cast<const int*>(control.p);
  kd::RoundInputs round;
  round.nwidths = 2;
  round.widths[0] = 4;
  round.widths[1] = Width;
  round.taps[0] = taps;
  round.taps[1] = taps + 4 * 4 * H;
  round.m = args;
  round.accepted = args + 1;
  round.next_greedy = args + 2;
  draft.bind_round(round);
  {
    const int inputs[] = {4, DecodeRows - 1, Next};
    control.copy_from_host(inputs, sizeof(inputs));
    INGINE_CHECK(draft.advance(Position, true, Temperature, Seed));
    draft.advanced(DecodeRows);
    INGINE_CHECK(draft.length() == Position + DecodeRows);
    INGINE_CHECK(copy_device<int>(draft.tokens_device(), G, stream) == want);
    INGINE_CHECK(copy_device<float>(draft.confidence(), G, stream) == want_conf);
    draft.save_checkpoint(ring.p);
    INGINE_CHECK(copy_device<std::uint16_t>(ring.p, ring.bytes / sizeof(std::uint16_t), stream) == want_ring);
    draft.adopt_checkpoint(Position);
  }
  draft.restore_checkpoint(prefix.p, Position);
  {
    const int inputs[] = {Width, Width - 1, Next};
    control.copy_from_host(inputs, sizeof(inputs));
    INGINE_CHECK(draft.advance(Position, true, 0.f, 0));
    draft.advanced(Width);
    draft.trim_advance(round.taps[1], Position, 2, Width);
    INGINE_CHECK(draft.length() == Position + 2);
    draft.save_checkpoint(ring.p);
    const auto trimmed = copy_device<std::uint16_t>(ring.p, ring.bytes / sizeof(std::uint16_t), stream);
    draft.adopt_checkpoint(Position);
    draft.restore_checkpoint(prefix.p, Position);
    draft.commit(round.taps[1], 2, Position, true);
    draft.save_checkpoint(ring.p);
    INGINE_CHECK(copy_device<std::uint16_t>(ring.p, ring.bytes / sizeof(std::uint16_t), stream) == trimmed);
  }
}

// Check only initialized slots in every K and V plane of the serialized checkpoint.
std::vector<std::uint16_t> committed_rows(DFlash2& draft, int start, int count, cudaStream_t stream) {
  constexpr int Planes = 10;
  const int width = 1024 / draft.tp_size();
  DeviceBuffer checkpoint(draft.checkpoint_bytes());
  draft.save_checkpoint(checkpoint.p);
  std::vector<std::uint16_t> rows(Planes * count * width);
  const auto* first = static_cast<const std::uint16_t*>(checkpoint.p) + start * width;
  const auto bytes = count * width * sizeof(std::uint16_t);
  INGINE_TEST_CUDA(cudaMemcpy2DAsync(rows.data(), bytes, first, checkpoint.bytes / Planes,
                                     bytes, Planes, cudaMemcpyDeviceToHost, stream));
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  return rows;
}

struct Outcome {
  std::vector<std::uint16_t> hidden, proposal_hidden, committed;
  std::vector<int> tokens;
  std::vector<float> confidence;
  bool operator==(const Outcome&) const = default;
};

std::vector<Outcome> collect(const std::filesystem::path& checkpoint, const Inputs& in, cudaStream_t stream,
                             int tp, bool nvfp4, bool fused, bool small = false) {
  // Compare bit-preserving execution changes at fixed draft quantization.
  const char* optimized = fused || small ? "1" : "0";
  const ScopedEnv commit("INGINE_DFLASH2_FUSED_COMMIT", optimized);
  const ScopedEnv direct("INGINE_DFLASH2_NVFP4_DIRECT_BF16", optimized);
  const ScopedEnv embed("INGINE_DFLASH2_FUSED_EMBED", optimized);
  const ScopedEnv proj("INGINE_DFLASH2_FUSED_PROJ", fused ? "1" : "0");
  const ScopedEnv head("INGINE_DFLASH2_FUSED_HEAD", fused ? "1" : "0");
  const ScopedEnv topk("INGINE_DFLASH2_GEMV_TOPK", small ? "1" : "0");
  DFlash2 rank0(checkpoint, stream, nvfp4, nullptr, tp, 0);
  rank0.bind_head(in.head, static_cast<const Bf*>(in.embed.p), static_cast<const float*>(in.norms.p));
  std::unique_ptr<DFlash2> rank1;
  if (tp == 2) rank1 = std::make_unique<DFlash2>(checkpoint, stream, nvfp4, nullptr, 2, 1);
  const auto* taps = static_cast<const Bf*>(in.taps.p);
  const auto* embeddings = static_cast<const Bf*>(in.embeddings.p);
  std::vector<Outcome> outcomes;
  for (int prefill : {3, LongPrompt}) {
    const int count = prefill == 3 ? DFlash2::block : DecodeRows;
    std::vector<std::uint16_t> committed;
    for (auto* rank : {&rank0, rank1.get()}) {
      if (!rank) continue;
      rank->reset();
      rank->commit(taps, prefill, 0);
      rank->commit(taps + prefill * 4 * H, count, prefill, true);
      const auto rows = committed_rows(*rank, prefill, count, stream);
      committed.insert(committed.end(), rows.begin(), rows.end());
    }
    const auto* hidden = rank1 ? DFlash2::forward_pair(rank0, *rank1, embeddings, true) : rank0.forward(embeddings);
    auto hidden_bits = copy_device<std::uint16_t>(hidden, G * H, stream);
    for (int anchor : {1, 2}) {
      const auto* greedy = rank1 ? DFlash2::propose_pair(rank0, *rank1, anchor, true) : rank0.propose(anchor);
      // forward() and propose() publish their hidden rows in the same stable device buffer.
      outcomes.push_back({hidden_bits, copy_device<std::uint16_t>(hidden, G * H, stream), committed,
                          copy_device<int>(greedy, G, stream), copy_device<float>(rank0.confidence(), G, stream)});
    }
    if (!rank1) {
      constexpr std::uint64_t seed = 0xd9119873aa502638ull;
      const auto sample = [&] {
        const auto tokens = copy_device<int>(rank0.propose(2, 0.83f, seed), G, stream);
        const auto ids = copy_device<int>(rank0.support_ids(), G * S, stream);
        const auto probs = copy_device<float>(rank0.support_probs(), G * S, stream);
        const auto picked = copy_device<int>(rank0.support_picked(), G, stream);
        for (int i = 0; i < G; ++i) {
          INGINE_CHECK(picked[i] >= 0 && picked[i] < S && ids[i * S + picked[i]] == tokens[i]);
          float total = 0.f;
          for (int j = 0; j < S; ++j) total += probs[i * S + j];
          INGINE_CHECK(std::abs(total - 1.f) < 2e-6);
        }
        return tokens;
      };
      const auto sampled = sample();
      INGINE_CHECK(copy_device<int>(rank0.propose(2), G, stream) == outcomes.back().tokens);
      INGINE_CHECK(sample() == sampled);
    }
  }
  if (tp == 1 && small && !nvfp4) {
    if (std::string_view(std::getenv("INKLING_DFLASH2_PRECISION")) == "fp8")
      sharded_selector_parity(rank0, in, stream);
    wrapped_advance_parity(rank0, in, stream);
  }
  return outcomes;
}
void selector_temperature_parity(const std::filesystem::path& checkpoint, const Inputs& in, cudaStream_t stream) {
  const ScopedEnv precision("INKLING_DFLASH2_PRECISION", "fp8");
  const ScopedEnv sampled("INGINE_DFLASH2_SAMPLED", "1");
  struct Proposal {
    std::vector<int> tokens, ids, picked;
    std::vector<float> probs, confidence;
    bool operator==(const Proposal&) const = default;
  };
  auto load = [&] {
    auto draft = std::make_unique<DFlash2>(checkpoint, stream, false, nullptr, 1, 0);
    draft->bind_head(in.head, static_cast<const Bf*>(in.embed.p), static_cast<const float*>(in.norms.p));
    draft->commit(static_cast<const Bf*>(in.taps.p), 3, 0);
    return draft;
  };
  auto propose = [&](DFlash2& draft, float temperature) {
    Proposal out;
    out.tokens = copy_device<int>(draft.propose(1, temperature, 97), G, stream);
    out.confidence = copy_device<float>(draft.confidence(), G, stream);
    if (temperature == 0.f) return out;  // Greedy proposals do not publish sampled support.
    out.ids = copy_device<int>(draft.support_ids(), G * S, stream);
    out.picked = copy_device<int>(draft.support_picked(), G, stream);
    out.probs = copy_device<float>(draft.support_probs(), G * S, stream);
    for (int row = 0; row < G; ++row) {
      float mass = 0.f;
      for (int j = 0; j < S; ++j) {
        const float q = out.probs[row * S + j];
        INGINE_CHECK(q >= 0.f && q <= 1.f);
        mass += q;
      }
      const int pick = out.picked[row];
      INGINE_CHECK(pick >= 0 && pick < S && out.ids[row * S + pick] == out.tokens[row]);
      INGINE_CHECK(out.probs[row * S + pick] > 0.f && std::abs(mass - 1.f) < 2e-6f);
    }
    return out;
  };
  std::array<Proposal, 2> expected;
  Proposal greedy, with_edges;
  {
    const ScopedEnv unscaled("INGINE_DFLASH2_SELECTOR_TEMP", "1");
    auto draft = load();
    expected[0] = propose(*draft, 0.8f * 0.7f);
    expected[1] = propose(*draft, 0.8f * 1.3f);
    greedy = propose(*draft, 0.f);
    with_edges = propose(*draft, 0.8f);
  }
  INGINE_CHECK(expected[0].probs != expected[1].probs);
  for (int i = 0; i < 2; ++i) {
    const ScopedEnv scaled("INGINE_DFLASH2_SELECTOR_TEMP", i ? "1.3" : "0.7");
    auto draft = load();
    INGINE_CHECK(draft->supports_device_loop());
    INGINE_CHECK(propose(*draft, 0.8f) == expected[i]);  // Eager warmup.
    INGINE_CHECK(propose(*draft, 0.8f) == expected[i]);  // Captured graph.
    INGINE_CHECK(propose(*draft, 0.f) == greedy);
  }

  // Each row of the fixture's head has 16 equal top logits. Disabling the edge
  // correction at construction must give uniform q, even after the env changes.
  const ScopedEnv no_edges("INGINE_DFLASH2_EDGE_SCALE", "0");
  auto draft = load();
  const ScopedEnv restore_edges("INGINE_DFLASH2_EDGE_SCALE", "1");
  const auto unary = propose(*draft, 0.8f);
  for (float q : unary.probs) INGINE_CHECK(q == 1.f / S);
  INGINE_CHECK(unary.probs != with_edges.probs);
}

struct Generation {
  std::vector<int> tokens, batches;
  int rounds = 0, accepted = 0, reused = 0;
  bool operator==(const Generation&) const = default;
};

struct GenerationRuns {
  Generation full, early, continuation;
  bool operator==(const GenerationRuns&) const = default;
};

std::vector<GenerationRuns> generate(const std::filesystem::path& target, const std::filesystem::path& draft,
                                 bool device, bool audit = false, bool adaptive = false,
                                 std::initializer_list<float> temperatures = {0.f, 0.83f}, bool nvfp4 = false) {
  const ScopedEnv loop("INGINE_DFLASH2_DEVICE_LOOP", device ? "1" : "0");
  RuntimeOptions options;
  options.model_dir = target;
  options.dflash2_dir = draft;
  options.draft_type = "dflash2";
  options.draft_nvfp4 = nvfp4;
  options.spec = options.head_nvfp4 = options.kv_fp8 = true;
  options.spec_widths = SpecWidths::Fine;
  options.spec_audit = audit;
  options.dflash2_adaptive = adaptive;
  options.max_ctx = 512;
  options.prefill_chunk = 128;
  options.park_mb = 0;
  auto generator = make_generator(options);
  auto run = [&](const std::vector<int>& prompt, int limit, const Sampling& sampling) {
    Generation result;
    const auto stats = generator->generate(prompt, limit, sampling, {}, [&](std::span<const int> batch) {
      result.batches.push_back(int(batch.size()));
      result.tokens.insert(result.tokens.end(), batch.begin(), batch.end());
      return true;
    });
    INGINE_CHECK(stats.used_dflash2 && stats.generated_tokens == limit && stats.spec_trace.empty());
    INGINE_CHECK(stats.spec_audit.size() == (audit ? std::size_t(stats.spec_rounds) : 0));
    int position = int(prompt.size());
    for (std::size_t i = 0; i < stats.spec_audit.size(); ++i) {
      const auto& r = stats.spec_audit[i];
      INGINE_CHECK(r.round_index == int(i) && r.position == position && r.eligible == r.width - 1);
      INGINE_CHECK(r.emitted == result.batches.at(i + 1) && r.trimmed == (r.emitted < r.accepted + 1));
      INGINE_CHECK(!r.probed_m8 && !r.teacher_forced && r.temperature == sampling.temperature);
      INGINE_CHECK(r.sampled == (sampling.temperature > 0));
      for (int j = 0; j < G; ++j) {
        INGINE_CHECK(r.conf[j] >= 0 && r.conf[j] <= 1);
        if (j >= r.eligible || r.sampled) INGINE_CHECK(r.in_support[j] == -1);
        else INGINE_CHECK(r.in_support[j] == 0 || r.in_support[j] == 1);
        if (j >= r.eligible || !r.sampled) {
          INGINE_CHECK(r.target_mass[j] == -1 && r.overlap[j] == -1 && r.picked_p[j] == -1 && r.picked_q[j] == -1);
        } else {
          INGINE_CHECK(r.target_mass[j] >= 0 && r.target_mass[j] <= 1.00001f);
          INGINE_CHECK(r.overlap[j] >= 0 && r.overlap[j] <= r.target_mass[j] + 1e-6f);
          INGINE_CHECK(r.picked_p[j] >= 0 && r.picked_q[j] > 0);
        }
      }
      position += r.emitted;
    }
    result.rounds = stats.spec_rounds;
    result.accepted = stats.spec_accepted;
    result.reused = stats.reused_tokens;
    return result;
  };
  std::vector<GenerationRuns> results;
  for (float temperature : temperatures) {
    Sampling sampling;
    sampling.temperature = temperature;
    sampling.seed = 97;
    // Repeated in-vocabulary IDs give the model a predictable continuation.
    std::vector<int> prompt(116, 198);
    // Distinct prompts keep each temperature's first prefill independent.
    prompt.front() = temperature == 0.8f ? 19 : temperature > 0.f ? 17 : 23;

    auto full = run(prompt, 32, sampling);
    INGINE_CHECK(full.rounds > 1);
    int limit = 0;
    for (int batch : full.batches) {
      if (batch > 1) break;
      limit += batch;
    }
    limit = limit < 31 ? limit + 1 : 2;

    // Force a fresh prefill for the shortened run, then check the exact live
    // prefix reused by its next turn.
    run({998, 999}, 2, sampling);
    auto early = run(prompt, limit, sampling);
    INGINE_CHECK(std::equal(early.tokens.begin(), early.tokens.end(), full.tokens.begin()));
    auto follow = prompt;
    follow.insert(follow.end(), early.tokens.begin(), early.tokens.end());
    follow.push_back(209);
    auto continuation = run(follow, 12, sampling);
    INGINE_CHECK(continuation.reused == int(prompt.size() + early.tokens.size()) - 1);
    results.push_back({std::move(full), std::move(early), std::move(continuation)});
  }
  return results;
}

void device_loop_parity(const std::filesystem::path& checkpoint) {
  const std::filesystem::path target(INGINE_MODEL_DIR);
  if (!std::filesystem::exists(target / "model.safetensors.index.json") &&
      !std::filesystem::exists(target / "model.safetensors")) {
    std::printf("skip: target checkpoint missing at %s\n", target.c_str());
    return;
  }
  const ScopedEnv precision("INKLING_DFLASH2_PRECISION", "fp8");
  const ScopedEnv fused_proj("INGINE_DFLASH2_FUSED_PROJ", "1");
  const ScopedEnv fused_commit("INGINE_DFLASH2_FUSED_COMMIT", "1");
  const ScopedEnv fp8_conv("INGINE_DFLASH2_FP8_CONV_PROJ", "1");
  const ScopedEnv direct_bf16("INGINE_DFLASH2_NVFP4_DIRECT_BF16", "1");
  const ScopedEnv shared_scale("INGINE_DFLASH2_NVFP4_SHARED_SCALE", "1");
  const ScopedEnv fused_embed("INGINE_DFLASH2_FUSED_EMBED", "1");
  const ScopedEnv fast_kernels("INGINE_DFLASH2_FAST_KERNELS", "1");
  const ScopedEnv fused_head("INGINE_DFLASH2_FUSED_HEAD", "0");
  const ScopedEnv gemv_topk("INGINE_DFLASH2_GEMV_TOPK", "1");
  const ScopedEnv exact_reject("INGINE_DFLASH2_EXACT_REJECT", "1");
  const ScopedEnv adaptive_ema("INGINE_DFLASH2_ADAPTIVE_EMA", "1");
  const ScopedEnv sampled("INGINE_DFLASH2_SAMPLED", "1");
  const ScopedEnv shortlist("INGINE_DFLASH2_SHORTLIST", "8192");
  const auto host = generate(target, checkpoint, false);
  {
    // Requantizing the convolution can change draft tokens and acceptance. Compare all emitted
    // greedy tokens to the BF16-convolution control, independently of round boundaries.
    const ScopedEnv legacy_conv("INGINE_DFLASH2_FP8_CONV_PROJ", "0");
    const auto baseline = generate(target, checkpoint, false, false, false, {0.f});
    INGINE_CHECK(baseline.front().full.tokens == host.front().full.tokens);
  }
  {
    const ScopedEnv no_precision_override("INKLING_DFLASH2_PRECISION");
    const auto packed = generate(target, checkpoint, true, false, false, {0.f}, true);
    INGINE_CHECK(packed.front().full.tokens == host.front().full.tokens);
  }
  const auto device = generate(target, checkpoint, true);
  INGINE_CHECK(host == device);
  const auto audited = generate(target, checkpoint, true, true);
  INGINE_CHECK(audited == device);
  auto check_scaled = [&](const char* multiplier, std::initializer_list<float> temperatures) {
    const ScopedEnv scale("INGINE_DFLASH2_SELECTOR_TEMP", multiplier);
    auto run = [&](const char* width_flag, bool device_loop) {
      const ScopedEnv dp("INGINE_DFLASH2_DP_WIDTH", width_flag);
      return generate(target, checkpoint, device_loop, false, true, temperatures);
    };
    const auto disabled = run("0", false);
    INGINE_CHECK(run("0", true) == disabled);
    const auto enabled = run("1", false);
    INGINE_CHECK(run("1", true) == enabled);
    std::size_t i = 0;
    for (float temperature : temperatures) {
      if (temperature > 0.f) INGINE_CHECK(enabled[i] == disabled[i]);
      else INGINE_CHECK(enabled[i].full.tokens == host.front().full.tokens);
      ++i;
    }
  };
  check_scaled("0.7", {0.f, 0.8f});
  check_scaled("1.3", {0.8f, 0.83f});
  std::puts("PASS solo DFlash2 device loop greedy and sampled generation, early stop and live prefix");
}
}  // namespace

void fast_kernels_crossing_parity(const std::filesystem::path& checkpoint, const Inputs& in, cudaStream_t stream) {
  const ScopedEnv precision("INKLING_DFLASH2_PRECISION", "fp8");
  const ScopedEnv fused_proj("INGINE_DFLASH2_FUSED_PROJ", "1");
  const ScopedEnv fused_head("INGINE_DFLASH2_FUSED_HEAD", "0");
  const ScopedEnv gemv_topk("INGINE_DFLASH2_GEMV_TOPK", "0");
  const ScopedEnv fast_restore("INGINE_DFLASH2_FAST_KERNELS");
  const auto* taps = static_cast<const Bf*>(in.taps.p);
  const auto* embeddings = static_cast<const Bf*>(in.embeddings.p);
  auto bf16_to_f32 = [](std::uint16_t bits) {
    std::uint32_t u = std::uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  auto run_pos = [&](bool fast, int pos) {
    INGINE_CHECK(setenv("INGINE_DFLASH2_FAST_KERNELS", fast ? "1" : "0", 1) == 0);
    DFlash2 draft(checkpoint, stream, false, nullptr, 1, 0);
    draft.bind_head(in.head, static_cast<const Bf*>(in.embed.p), static_cast<const float*>(in.norms.p));
    draft.commit(taps, pos, 0);
    const auto* hidden = draft.forward(embeddings);
    auto h = copy_device<std::uint16_t>(hidden, G * H, stream);
    auto tok = copy_device<int>(draft.propose(1), G, stream);
    return std::pair(std::move(h), std::move(tok));
  };
  // Check both sides of the short_attention cutoff (120+8 == 128 vs 121+8 == 129).
  for (int pos : {120, 121}) {
    const auto [h0, t0] = run_pos(false, pos);
    const auto [h1, t1] = run_pos(true, pos);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    float max_diff = 0.f, worst_ref = 0.f;
    int max_ulp = 0;
    for (std::size_t i = 0; i < h0.size(); ++i) {
      const float a = bf16_to_f32(h0[i]), b = bf16_to_f32(h1[i]);
      const float d = std::fabs(a - b);
      if (d > max_diff) {
        max_diff = d;
        worst_ref = a;
      }
      sum_sq_err += double(d) * d;
      sum_sq_ref += double(a) * a;
      if ((h0[i] ^ h1[i]) < 0x8000u)
        max_ulp = std::max(max_ulp, std::abs(int(h0[i]) - int(h1[i])));
    }
    const double rel_rms = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    std::printf("DFlash2 fast vs legacy pos=%d rel_rms=%.6f max_abs=%.6f (at ref=%.4f) max_ulp=%d tok_match=%d\n",
                pos, rel_rms, max_diff, worst_ref, max_ulp, int(t0 == t1));
    INGINE_CHECK(rel_rms < 0.03);
    INGINE_CHECK(t0 == t1);
  }
  // Check crossing graph replay landing on short (118+2 == 120) and long (118+4 == 122) sides,
  // including first-call advance() before any propose() warmup.
  INGINE_CHECK(setenv("INGINE_DFLASH2_FAST_KERNELS", "1", 1) == 0);
  DFlash2 draft(checkpoint, stream, false, nullptr, 1, 0);
  draft.bind_head(in.head, static_cast<const Bf*>(in.embed.p), static_cast<const float*>(in.norms.p));
  constexpr int Start = 118, Next = 2;
  DeviceBuffer control(3 * sizeof(int)), prefix(draft.checkpoint_bytes());
  const auto* args = static_cast<const int*>(control.p);
  kd::RoundInputs round;
  round.nwidths = 2;
  round.widths[0] = 2;
  round.widths[1] = 4;
  round.taps[0] = taps + std::size_t(Start) * 4 * H;
  round.taps[1] = taps + std::size_t(Start) * 4 * H;
  round.m = args;
  round.accepted = args + 1;
  round.next_greedy = args + 2;
  draft.bind_round(round);
  draft.commit(taps, Start, 0);
  draft.save_checkpoint(prefix.p);
  for (int pass = 0; pass < 2; ++pass) {
    for (int accepted : {1, 3}) {
      const int inputs[] = {accepted + 1, accepted, Next};
      draft.restore_checkpoint(prefix.p, Start);
      control.copy_from_host(inputs, sizeof(inputs));
      INGINE_CHECK(draft.advance(Start, true, 0.f, 0));
      draft.advanced(accepted + 1);
      const auto graph_tok = copy_device<int>(draft.tokens_device(), G, stream);
      const auto graph_conf = copy_device<float>(draft.confidence(), G, stream);
      draft.restore_checkpoint(prefix.p, Start);
      draft.commit(round.taps[0], accepted + 1, Start, true);
      const auto eager_tok = copy_device<int>(draft.propose(Next), G, stream);
      const auto eager_conf = copy_device<float>(draft.confidence(), G, stream);
      INGINE_CHECK(graph_tok == eager_tok);
      INGINE_CHECK(graph_conf == eager_conf);
    }
  }
  unsetenv("INGINE_DFLASH2_FAST_KERNELS");
  std::puts("PASS DFlash2 fast vs legacy crossing cutoff (pos=120/121 & crossing graph)");
}

int main() {
  const ScopedEnv selector_temp("INGINE_DFLASH2_SELECTOR_TEMP"), edge_scale("INGINE_DFLASH2_EDGE_SCALE");
  const ScopedEnv dp_width("INGINE_DFLASH2_DP_WIDTH"), dp_rate("INGINE_DFLASH2_DP_RATE");
  const ScopedEnv dp_gamma("INGINE_DFLASH2_DP_GAMMA"), dp_costs("INGINE_DFLASH2_DP_COSTS");
  if (skip_without_gpu()) return kSkip;
  const char* dir = std::getenv("INKLING_DFLASH2_DIR");
  const auto checkpoint = dir && *dir ? std::filesystem::path(dir) :
      std::filesystem::path(INGINE_MODEL_DIR).parent_path() / "Inkling-2-Mini-DFlash2";
  if (!std::filesystem::exists(checkpoint)) {
    std::printf("skip: DFlash2 checkpoint missing at %s\n", checkpoint.c_str());
    return kSkip;
  }
  unsetenv("INGINE_DFLASH2_SHORTLIST");
  unsetenv("INKLING_DFLASH2_DUMP");
  unsetenv("INKLING_DFLASH2_CUMULATIVE_CONFIDENCE");
  unsetenv("INKLING_DFLASH2_PROFILE");
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    const Inputs inputs(stream);
    sharded_head_offset(inputs, stream);
    fast_kernels_crossing_parity(checkpoint, inputs, stream);
    selector_temperature_parity(checkpoint, inputs, stream);
    for (const char* precision : {"fp8", "hybrid", "nvfp4", "bf16"}) {
      const bool nvfp4 = std::string_view(precision) == "nvfp4";
      if (nvfp4) unsetenv("INKLING_DFLASH2_PRECISION");
      else INGINE_CHECK(setenv("INKLING_DFLASH2_PRECISION", std::string_view(precision) == "bf16" ? "" : precision, 1) == 0);
      for (int tp : {1, 2}) {
        const auto unfused = collect(checkpoint, inputs, stream, tp, nvfp4, false);
        const auto fused = collect(checkpoint, inputs, stream, tp, nvfp4, true);
        std::printf("DFlash2 fused parity, precision=%s TP=%d\n", precision, tp);
        INGINE_CHECK(fused == unfused);
        const auto small = collect(checkpoint, inputs, stream, tp, nvfp4, false, true);
        INGINE_CHECK(small == unfused);
      }
    }
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
  device_loop_parity(checkpoint);
  std::puts("PASS model_dflash2_fused");
}
