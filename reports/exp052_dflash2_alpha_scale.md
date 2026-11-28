# EXP-052: Multi-Temperature `tv_accept` Scaling on `DFlash2` (`2.33M` On-Policy Tokens, `2,000` Steps)

- **Date:** 2026-11-28
- **Branch / Commit:** `feat/alpha-p1-scale-tv` (`91b7a53`)
- **Hardware:** `1× NVIDIA GB10` (DGX Spark, `128 GB` UMA, `0 CU`)
- **Base Drafter:** `incoai/Inkling-2-Mini-DFlash2` (5 layers, `BLOCK=8`, `Γ=7`, `W=2048`)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`30B-A3.6B`, strict 100% lossless verification)
- **Verdict:** **`NO-GO` for production deployment** (measured the asymptotic ceiling of fine-tuning the existing 5-layer `Γ=7` drafter and identified exact root causes + next structural lever `ARCH-06b`).

![EXP-052 Scaling Results](../docs/assets/exp052_dflash2_alpha_scale.png)

---

## 1. Objective & Experimental Setup

Following the `EXP-050` pilot (`535K` tokens, frozen codebooks, `T ∈ {0.8, 1.0}`, which lifted live `T=1.0` by `+3.00% tok/s` / `+4.55% α+1` on 3/3 seeds while dipping `-1.89%` at `T=0.0`), `EXP-052` tested whether scaling the on-policy distillation pipeline by **`4.4×` tokens** with **multi-temperature `tv_accept` (`T=0.25, 0.8, 1.0`)** and **gently unfrozen codebooks (`lr=3e-6`)** could lift lossless `α+1` simultaneously across `T=0.0`, `T=0.8`, and `T=1.0`.

### Pipeline Configuration
1. **Phase 1 (On-Policy Rollouts, `collect_rollouts.py`):**
   - `2,500 / 2,500` trajectories collected from live native `ingine-serve` (`c=24`, `max_tokens=1536`, mixed temperatures & reasoning efforts).
   - **Leakage Screening:** All external prompts screened against **`1,527` excluded evaluation prompts** (`speedbench-v1`, `speedbench-guard-v1`, `speedbench-agent-v1`, `gsm8k_test`, `alpha_audit_p1`).
2. **Phase 2 (Native BF16 Target Taps, `ingine-dump-taps`):**
   - `2,500` sequences → **`2,330,203` tokens** extracted into `36` shards (`41 GB`) in `678.9 s` (`3,432.3 tok/s`), split into `2,375` train sequences (`1,695,647` anchors) and `125` val sequences (`1,024 / 92,411` fixed val anchors).
3. **Phase 3 (Distillation, `train.py`):**
   - `--stage full --loss-mode tv_accept --temps 0.25,0.8,1.0 --teacher-bf16`
   - `--steps 2000 --batch-size 8 --grad-accum 4` (effective batch `32`), cosine schedule with `warmup_frac=0.08`
   - `--lr-backbone 1.5e-5 --lr-selector 1.5e-5 --lr-codebook 3e-6 --unary-weight 0.5`
   - Completed `2,000 / 2,000` steps in `6,824 s` (`1h 53m`, `~0.335 step/s`). Saved both `best` (`step 1900`, highest 3-regime `α+1` sum) and `latest` (`step 2000`).
4. **Phase 4 (Live Native A/B, `ingine-bench --spec-audit`):**
   - Compared `BASE` vs `best (s1900)` vs `latest (s2000)` on the `10`-prompt held-out `alpha_audit_p1` suite (`--dense-fp8 --kv-fp8 --spec --draft-type dflash2 --dflash2-adaptive --spec-widths fine2 --tokens 512`) across `T=0.0` (`seed=42`), `T=0.8` (`seeds 42, 101, 202`), and `T=1.0` (`seeds 42, 101, 202`).

---

## 2. Offline Validation Trajectory (`1,024` Fixed Val Anchors)

| Step | Score (`Σ α+1`) | `val_loss` | `α+1 (T=0)` | `α+1 (T=0.8)` | `α+1 (T=1.0)` | `calib_gap (T=0.8)` | `calib_gap (T=1.0)` | `top16_mass (T=0.8)` | `greedy_acc_p0` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (base) | `14.0455` | `-0.1846` | `4.7285` | `4.6743` | `4.6427` | `0.1545` | `0.1479` | `0.8380` | `85.84%` |
| `100` | `14.0873` | `-0.1852` | `4.7549` | `4.6821` | `4.6503` | `0.1551` | `0.1484` | `0.8398` | `85.84%` |
| `300` (peak LR dip) | `13.9992` | `-0.1813` | `4.6943` | `4.6660` | `4.6389` | `0.1550` | `0.1480` | `0.8366` | `84.96%` |
| `500` | `14.0735` | `-0.1881` | `4.7441` | `4.6807` | `4.6487` | `0.1525` | `0.1459` | `0.8336` | `85.64%` |
| `800` | `14.1074` | `-0.1915` | `4.7490` | `4.6966` | `4.6618` | `0.1515` | `0.1448` | `0.8332` | `85.94%` |
| `1000` | `14.0930` | `-0.1909` | `4.7314` | `4.6980` | `4.6635` | `0.1515` | `0.1451` | `0.8340` | `85.94%` |
| `1200` | `14.1127` | `-0.1913` | `4.7646` | `4.6905` | `4.6576` | `0.1498` | `0.1433` | `0.8323` | `85.74%` |
| `1500` | `14.1095` | `-0.1919` | `4.7393` | `4.7008` | `4.6695` | `0.1505` | `0.1439` | `0.8344` | `85.74%` |
| `1700` | `14.1179` | `-0.1938` | `4.7383` | `4.7063` | `4.6732` | `0.1501` | `0.1436` | `0.8347` | `86.04%` |
| **`1900` (`best`)** | **`14.1270`** | `-0.1945` | **`4.7441`** (`+0.016`) | **`4.7082`** (`+0.034`) | **`4.6747`** (`+0.032`) | `0.1497` | `0.1432` | `0.8337` | `86.04%` |
| **`2000` (`latest`)** | `14.1193` | **`-0.1949`** | `4.7412` (`+0.013`) | `4.7053` (`+0.031`) | `4.6727` (`+0.030`) | **`0.1488`** | **`0.1424`** | `0.8332` | `86.04%` |

---

## 3. Live Native A/B Results (`1× GB10`, `ingine-bench --spec-audit`)

### Aggregate Summary

| Regime | Checkpoint | Mean `tok/s` | `Δ tok/s` | Mean `α+1` | `Δ α+1` | Pooled `α+1` | Rounds | `mean_w` | `zero%` | Per-Seed (`tok/s` / `α+1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T=0.0` | `BASE` | `96.83` | base | `3.501` | base | `3.482` | `1,443` | `4.753` | `21.28%` | `s42: 96.83 / 3.501` |
| `T=0.0` | `best (s1900)` | `94.87` | `-2.02%` | `3.472` | `-0.84%` | `3.455` | `1,454` | `4.876` | `23.87%` | `s42: 94.87 / 3.472` |
| `T=0.0` | `latest (s2000)` | `95.52` | `-1.34%` | **`3.524`** | **`+0.66%`** | **`3.510`** | `1,431` | `4.984` | `23.41%` | `s42: 95.52 / 3.524` |
| `T=0.8` | `BASE` | `86.22` | base | `3.131` | base | `3.111` | `4,753` | `4.467` | `21.65%` | `s42: 87.37/3.187, s101: 81.99/2.921, s202: 89.31/3.284` |
| `T=0.8` | `best (s1900)` | `84.62` | `-1.86%` | `3.078` | `-1.70%` | `3.062` | `4,809` | `4.418` | `22.06%` | `s42: 82.26/2.936, s101: 89.71/3.317, s202: 81.90/2.980` |
| `T=0.8` | `latest (s2000)` | `84.82` | `-1.62%` | `3.060` | `-2.27%` | `3.043` | `4,857` | `4.410` | `22.52%` | `s42: 83.90/3.019, s101: 83.62/3.001, s202: 86.95/3.160` |
| `T=1.0` | `BASE` | `83.01` | base | `2.976` | base | `2.963` | `5,063` | `4.318` | `23.58%` | `s42: 84.83/3.059, s101: 82.94/2.977, s202: 81.26/2.892` |
| `T=1.0` | `best (s1900)` | `82.60` | `-0.49%` | `2.964` | `-0.42%` | `2.955` | `5,062` | `4.302` | `22.09%` | `s42: 80.32/2.877, s101: 85.61/3.096, s202: 81.89/2.918` |
| `T=1.0` | `latest (s2000)` | **`83.75`** | **`+0.89%`** | **`3.005`** | **`+0.98%`** | **`2.997`** | `4,995` | `4.351` | `23.66%` | `s42: 83.40/2.986, s101: 83.83/3.026, s202: 84.03/3.004` |

### Comparison vs. `EXP-050` Pilot

| Experiment | Data / Steps | Codebooks | Temps | Live `T=0.0` `tok/s` (`α+1`) | Live `T=0.8` `tok/s` | Live `T=1.0` `tok/s` (`α+1`) |
|---|---|---|---|---|---|---|
| `EXP-050` | `535K` tok / `800` steps | **Frozen** | `0.8, 1.0` | `-1.89%` (`-1.5%`) | `~0.0%` | **`+3.00%` (`+4.55%`, 3/3 seeds)** |
| `EXP-052` (`latest`) | `2.33M` tok / `2,000` steps | Unfrozen (`3e-6`) | `0.25, 0.8, 1.0` | `-1.34%` (**`+0.66%`**) | `-1.62%` | `+0.89%` (`+0.98%`, 2/3 seeds) |

---

## 4. Root-Cause Diagnosis

1. **Asymptotic Ceiling of Fine-Tuning Pretrained 5-Layer `Γ=7` `DFlash2`:**
   Even with `2.33M` native on-policy tokens, `BF16` teacher logits, and exact `tv_accept` loss across `2,000` steps, offline `pred_alpha_p1` gains plateaued at **`+0.33%` (`T=0.0`)**, **`+0.72%` (`T=0.8`)**, and **`+0.69%` (`T=1.0`)**. The stock `incoai/Inkling-2-Mini-DFlash2` checkpoint is already near the representational ceiling of a 5-layer `BLOCK=8` drafter.
2. **Codebook Drift Reduced Top-16 Support Mass (`top16_mass`):**
   Unfreezing the `102.9M`-parameter selector codebooks (`--lr-codebook 3e-6`) caused `top16_mass_t08` to drop steadily from **`0.8380 → 0.8332` (`-0.0048`)** and `greedy_miss_in_top16_pct` from `53.64% → 51.75%`. This mild narrowing improved in-distribution calibration (`calib_gap -0.0056`) while hurting out-of-distribution robustness on held-out prompts (`zero%` increased by `+2.1 pp` at `T=0.0`).
3. **Sharpened Selector Confidence Widened `DpWidthPolicy` Proposals (`mean_w`):**
   At `T=0.0`, `latest (s2000)` actually **beat `BASE` in acceptance (`α+1 = 3.524 vs 3.501`, `+0.66%`, `1,431 vs 1,443` rounds)**, yet ran `-1.34%` slower (`95.52 vs 96.83 tok/s`). The `spec-audit` log pinpoints why: `T=0.25` training sharpened selector edge confidence, causing `DpWidthPolicy` to propose wider verification blocks (`mean_w = 4.984 vs 4.753`, `+0.23` rows/round) whose extra verify latency outweighed the `+0.023` token gain.
4. **High Trajectory Variance on 10 Free-Sampled Prompts:**
   At `T=0.8`, `BASE` itself swung by **`~9%`** across seeds (`81.99` on `s101` vs `89.31` on `s202`) because free sampling diverges into different response paths. Small `1–3%` drafter shifts require either full `ALL 73` evaluation or fixed-prefix teacher-forced acceptance scoring.

---

## 5. Strategic Implications & Next Lossless Direction (`ARCH-06b`)

Fine-tuning the existing `Γ=7` (`BLOCK=8`) drafter is confirmed to be a **`0–3%` micro-lever**. Reaching **`500+ tok/s` strictly lossless** on `1× RTX PRO 6000` (`ALL 73`, currently `438.3 tok/s`, needing `+14.1%`) requires structural levers:

1. **`ARCH-06b` · Looped 2-Layer (`K=3..4`) `Γ=15` (`BLOCK=16`, `W=4K–8K`) `DFlash2` Core:**
   Informed by our concurrent architectural audit of recurrent-depth retrofitting (`Looped-Qwen3.8` / `arXiv:2610.02185`), `DFlash2` has a unique structural advantage over autoregressive target models: its committed context `K/V` comes **exclusively from frozen target taps (`fc(taps)`)**. Looping a **2-layer recurrent core `K=3..4` times (`6–8` effective layers)** therefore enables:
   - **Zero-Cost Context-KV Aliasing:** all `K` loop passes reuse the exact same committed `K/V` ring buffers (`0` extra KV VRAM, `0` extra commit projections, `2.5×–5×` smaller KV rings than an unlooped 8–10L `W=4K–8K` drafter).
   - **L2 Residency on `RTX PRO 6000` (`128 MiB` L2):** a 2-layer NVFP4 core weighs only **`~91 MB`** (vs `365.6 MiB` for 5 unique FP8 layers), allowing passes `2..K` to run L2-resident while executing the `259 MB` target `lm_head` only **once** at exit (plus zero-cost **drafter-internal `LoopCD-Hidden`** before `lm_head`, 100% lossless via target verification).
   - *(Note on `1× GB10` `24 MiB` L2: a full-width DFlash2 layer is `73.1 MiB` FP8 / `43.4 MiB` NVFP4, exceeding GB10 L2; GB10-specific L2 residency would require a narrower `≤18 MiB` core.)*
2. **Direct Per-Round `ms/step` Reduction on Blackwell:** NVFP4 draft weights, fused draft kernel launches, and verify-step latency cuts on `sm_120a` / `sm_121a`.
3. **`ARCH-09b` Prefill (`PREFILL-01..05`):** Independent high-ROI track to lift `1× GB10` `8K` cold prefill (`4,774 → 5,500–6,000+ tok/s`) and `128K` prefill (`3,885 → 4,400+ tok/s`).
