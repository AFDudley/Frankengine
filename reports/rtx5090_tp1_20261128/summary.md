# Frankengine Benchmark Report — `rtx5090-tp1`

## System & Build Fingerprint
- **Timestamp (UTC):** `2026-11-28T20:24:58Z`
- **GPU:** `NVIDIA GeForce RTX 5090` (Driver `580.178.04`, CUDA `13.0`)
- **Peak GPU Memory (NVML):** **`30882 MiB`** (`30.16 GiB`)
- **Host:** `Linux 6.8.0-146-generic (x86_64)` · CPU `AMD Ryzen 9 7950X 16-Core Processor` · RAM `187.8 GiB`
- **Frankengine:** `main` @ `bf9a5f6`
- **Served Model:** `inkling-2-mini` · **`max_model_len = 262144`**
- **Gates:** Greedy Repeatability = **`PASS`** · Needles = **`FAIL`**

## 1. Core Headline Prompts
| Workload | Prompt (cached) | Comp | TTFT (s) | Decode (tok/s) | E2E (tok/s) | Avg ITL (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `short_code_greedy_cold` | 36 (0) | 160 | 0.0469 | **917.3** | 726.4 | 1.09 |
| `short_code_greedy_warm` | 36 (36) | 160 | 0.0029 | **923.0** | 913.4 | 1.08 |
| `short_chat_greedy` | 31 (0) | 160 | 0.0235 | **441.5** | 417.1 | 2.26 |
| `sampled_code_t07_thinking_off` | 36 (0) | 256 | 0.0243 | **676.0** | 637.6 | 1.48 |
| `sampled_code_t07_thinking_on` | 34 (0) | 256 | 0.0331 | **524.3** | 492.8 | 1.91 |

## 2. 8-Category Prompt Diversity Suite (Mean: **`599.8 tok/s`**)
| Category | Prompt | Comp | TTFT (s) | Decode (tok/s) | ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|
| `code` | 35 | 256 | 0.0228 | **686.2** | 7.77 / 8.57 |
| `math` | 44 | 256 | 0.0286 | **726.6** | 7.1 / 7.86 |
| `json` | 52 | 256 | 0.025 | **501.4** | 6.81 / 9.07 |
| `html` | 48 | 256 | 0.0285 | **628.7** | 7.7 / 8.61 |
| `prose` | 44 | 256 | 0.0244 | **427.2** | 5.78 / 7.6 |
| `narrative` | 45 | 196 | 0.0245 | **387.8** | 5.4 / 7.22 |
| `summary` | 52 | 250 | 0.0245 | **430.6** | 5.67 / 7.52 |
| `counting` | 46 | 245 | 0.0242 | **1009.7** | 7.0 / 8.31 |

## 3. Context Scaling Curve (Cold Prefill + Warm Decode)
| Context | Cold Prompt | Cold TTFT (s) | Cold Prefill (tok/s) | Warm Greedy TTFT (s) | Warm Greedy Decode (tok/s) | Warm Sampled `T=0.7` TTFT (s) | Warm Sampled Decode (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4K** | 4046 | 0.1716 | **23578.0** | 0.0295 (4054 cached) | **437.8** | 0.0309 (4309 cached) | **526.3** |
| **16K** | 16454 | 0.7069 | **23277.8** | 0.0318 (16464 cached) | **521.5** | 0.0309 (16765 cached) | **587.9** |
| **32K** | 32998 | 1.4619 | **22572.6** | 0.0362 (33008 cached) | **484.1** | 0.0352 (33309 cached) | **516.6** |
| **64K** | 66091 | 3.1985 | **20662.9** | 0.0434 (66101 cached) | **467.9** | 0.0419 (66402 cached) | **526.4** |
| **125K** | 129057 | 7.3423 | **17577.1** | 0.056 (129067 cached) | **339.1** | 0.0548 (129368 cached) | **390.5** |
| **234K** | 241812 | 17.6976 | **13663.5** | 0.0776 (241820 cached) | **290.4** | 0.079 (242121 cached) | **344.7** |

## 4. Multi-Turn Coding Agent (`temp=0.7`) & File-Edit Refactor (`temp=0`)
| Test | Prompt (cached) | Comp | TTFT (s) | Decode (tok/s) |
|---|---:|---:|---:|---:|
| `agent_turn_1` | 5406 (0) | 182 | 0.218 | **490.6** |
| `agent_turn_2` | 5623 (5587) | 60 | 0.0308 | **706.2** |
| `agent_turn_3` | 5732 (5682) | 142 | 0.0294 | **793.8** |
| `agent_turn_4` | 5907 (5873) | 200 | 0.029 | **619.1** |
| `file_edit_refactor` | 1492 (0) | 320 | 0.0749 | **946.3** |

## 5. Needle-in-a-Haystack Exact Passkey Retrieval
| Target | Prompt Tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Result |
|---|---:|---:|---:|---:|---|
| **65K** | 65530 | 3.1478 | 20817.7 | 248.0 | **`FAIL`** |
| **122K** | 122062 | 6.8565 | 17802.3 | 438.5 | **`PASS`** |
| **240K** | 239870 | 17.5765 | 13647.2 | 161.0 | **`PASS`** |
