#!/usr/bin/env python3
"""Distill a DFlash2 checkpoint on generated sequences and their native target taps."""

import argparse
import json
import math
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from .looped_model import BLOCK_SIZES, MAX_LOOP_PASSES, WINDOWS, Looped2LDFlash2, LoopedDFlash2Adapter
    from .model import (
        BLOCK, HIDDEN, MASK_TOKEN_ID, NUM_TAPS, TOP_K, WINDOW,
        DFlash2DraftModel, embed_tokens, load_target_head_and_embed, softcap,
    )
else:
    from looped_model import BLOCK_SIZES, MAX_LOOP_PASSES, WINDOWS, Looped2LDFlash2, LoopedDFlash2Adapter
    from model import (
        BLOCK, HIDDEN, MASK_TOKEN_ID, NUM_TAPS, TOP_K, WINDOW,
        DFlash2DraftModel, embed_tokens, load_target_head_and_embed, softcap,
    )

DEFAULT_TEMPS = (0.25, 0.8, 1.0)
LOOPED_ARCHS = {model.arch: model for model in (LoopedDFlash2Adapter, Looped2LDFlash2)}


@dataclass(frozen=True)
class Sequence:
    tokens: np.ndarray
    taps: np.ndarray
    prompt_len: int

    @property
    def anchors(self):
        return self.anchor_count(BLOCK)

    def anchor_count(self, block_size):
        return max(0, len(self.tokens) - self.prompt_len - block_size + 1)


def load_sequences(data_dir):
    sequences = []
    for path in sorted(Path(data_dir).glob("shard_*.meta.json")):
        meta = json.loads(path.read_text())
        rows = meta["num_tokens"]
        if (meta["hidden"], meta["num_taps"]) != (HIDDEN, NUM_TAPS) or rows < 1:
            raise ValueError(f"Invalid tap dimensions in {path}")
        if meta["num_seqs"] != len(meta["seqs"]):
            raise ValueError(f"Invalid sequence count in {path}")
        stem = path.name.removesuffix(".meta.json")
        token_file, tap_file = (path.with_name(stem + suffix) for suffix in (".tokens.bin", ".taps.bin"))
        if token_file.stat().st_size != rows * 4 or tap_file.stat().st_size != rows * NUM_TAPS * HIDDEN * 2:
            raise ValueError(f"Binary size disagrees with {path}")
        tokens = np.memmap(token_file, mode="r", dtype="<i4", shape=(rows,))
        taps = np.memmap(tap_file, mode="r", dtype="<u2", shape=(rows, NUM_TAPS, HIDDEN))
        end = 0
        for seq in meta["seqs"]:
            offset, length, prompt_len = (seq[k] for k in ("offset", "length", "prompt_len"))
            if offset != end or not 0 <= prompt_len <= length or offset + length > rows:
                raise ValueError(f"Invalid sequence range in {path}: {seq}")
            end = offset + length
            sequences.append(Sequence(tokens[offset:end], taps[offset:end], prompt_len))
        if end != rows:
            raise ValueError(f"Incomplete sequence ranges in {path}")
    if len(sequences) < 2:
        raise ValueError("Training and held-out validation require at least two sequences")
    return sequences


def split_sequences(sequences, fraction, seed):
    order = np.random.default_rng(seed).permutation(len(sequences))
    count = max(1, min(len(sequences) - 1, round(len(sequences) * fraction)))
    return [sequences[i] for i in order[count:]], [sequences[i] for i in order[:count]]


class Anchors:
    def __init__(self, sequences, block_size=BLOCK):
        self.sequences = sequences
        self.block_size = block_size
        self.ends = np.cumsum([seq.anchor_count(block_size) for seq in sequences]).tolist()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def batch(self, indices, ctx_len, device):
        rows = []
        for index in indices:
            seq_id = bisect_right(self.ends, index)
            seq = self.sequences[seq_id]
            anchor = seq.prompt_len + index - (self.ends[seq_id - 1] if seq_id else 0)
            rows.append((seq, anchor, max(0, anchor - ctx_len)))
        width = max(anchor - start for _, anchor, start in rows)
        size = len(rows)
        ctx = np.zeros((size, width, NUM_TAPS, HIDDEN), dtype=np.uint16)
        ctx_mask = np.zeros((size, width), dtype=bool)
        ctx_pos = np.zeros((size, width), dtype=np.int64)
        gamma = self.block_size - 1
        block_pos = np.empty((size, self.block_size), dtype=np.int64)
        block_ids = np.full((size, self.block_size), MASK_TOKEN_ID, dtype=np.int64)
        predecessors = np.empty((size, gamma), dtype=np.int64)
        teacher = np.empty((size, gamma, HIDDEN), dtype=np.uint16)
        for i, (seq, anchor, start) in enumerate(rows):
            length = anchor - start
            ctx[i, :length] = seq.taps[start:anchor]
            ctx_mask[i, :length] = True
            ctx_pos[i, :length] = np.arange(start, anchor)
            block_pos[i] = np.arange(anchor, anchor + self.block_size)
            block_ids[i, 0] = seq.tokens[anchor]
            predecessors[i] = seq.tokens[anchor:anchor + gamma]
            teacher[i] = seq.taps[anchor:anchor + gamma, -1]

        def tensor(array):
            return torch.from_numpy(array).to(device)

        return (
            tensor(ctx.view(np.int16)).view(torch.bfloat16), tensor(ctx_mask), tensor(ctx_pos),
            tensor(block_ids), tensor(block_pos), tensor(predecessors),
            tensor(teacher.view(np.int16)).view(torch.bfloat16),
        )


def configure_stage(model, stage, freeze_codebooks=False, lr_codebook=None, *,
                    freeze_base=False, train_selector_projection=True, lr_mixer=None):
    full = stage == "full"
    model.requires_grad_(full)
    selector = model.candidate_selector
    # Keep FP32 master parameters and Adam moments for the trained components.
    if freeze_base:
        model.base.requires_grad_(False)
        if train_selector_projection:
            selector.hidden_projection.float().requires_grad_(True)
        if full:
            model.mixer.float()
    elif full:
        model.float()
    else:
        selector.float().requires_grad_(True)
    if freeze_codebooks:
        selector.predecessor_codebook.requires_grad_(False)
        selector.successor_codebook.requires_grad_(False)
    if getattr(model, "loop_passes", None) == 1:
        model.mixer.requires_grad_(False)

    selector_params = {id(parameter) for parameter in selector.parameters()}
    mixer = getattr(model, "mixer", None)
    mixer_params = {id(parameter) for parameter in mixer.parameters()} if mixer is not None else set()
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        codebook = name.endswith("_codebook")
        if codebook and lr_codebook is not None:
            component = "codebook"
        elif id(parameter) in mixer_params:
            component = "mixer"
        else:
            component = "selector" if id(parameter) in selector_params else "backbone"
        # Decaying a codebook would update even the vocabulary rows with no gradient.
        decay = 0.0 if parameter.ndim <= 1 or codebook else 0.01
        groups.setdefault((component, decay), []).append(parameter)
    param_groups = []
    for (component, decay), parameters in groups.items():
        group = {"name": component, "weight_decay": decay, "params": parameters}
        if component == "codebook":
            group["lr"] = lr_codebook
        elif component == "mixer" and lr_mixer is not None:
            group["lr"] = lr_mixer
        param_groups.append(group)
    return param_groups


def kl_rows(target, student, temperature):
    p = F.log_softmax(target / temperature, dim=-1)
    q = F.log_softmax(student / temperature, dim=-1)
    return (p.exp() * (p - q)).sum(dim=-1)


def support_overlap(target, top_ids, scores, temperature):
    scaled = target / temperature
    p = (scaled.gather(-1, top_ids) - scaled.logsumexp(-1, keepdim=True)).exp()
    q = (scores / temperature).softmax(-1)
    return p.sum(-1), torch.minimum(p, q).sum(-1)


def tv_accept_rows(target, top_ids, scores, temperature):
    mass, overlap = support_overlap(target, top_ids, scores, temperature)
    accept_loss = -overlap.clamp_min(1e-6).cumprod(-1).sum(-1) / overlap.shape[-1]
    return mass - overlap + accept_loss.unsqueeze(-1)


def tv_rows(target, student, temperature):
    p = (target / temperature).softmax(-1)
    q = (student / temperature).softmax(-1)
    return 0.5 * (p - q).abs().sum(-1)


def proposal_loss(model, hidden, target, head, predecessors, full, unary_weight, loss_mode, temps, ce_weight):
    with torch.set_grad_enabled(full and torch.is_grad_enabled()):
        unary = F.linear(hidden, head).float()
    tv_accept = loss_mode == "tv_accept"
    top_ids, scores = model.score_selector_reached(hidden, unary, predecessors, top_k=TOP_K)
    t_top = target.gather(-1, top_ids)
    if tv_accept:
        selector_loss = torch.stack([
            tv_accept_rows(target, top_ids, scores, temperature) for temperature in temps
        ]).mean(0)
    else:
        selector_loss = 0.5 * (0.8 ** 2) * kl_rows(t_top, scores, 0.8) + 0.5 * kl_rows(t_top, scores, 1.0)
    if ce_weight > 0:
        selector_loss = selector_loss + ce_weight * F.cross_entropy(
            scores.transpose(1, 2), t_top.argmax(-1), reduction="none",
        )
    if full:
        u_soft = softcap(unary)
        if tv_accept:
            unary_loss = tv_rows(target, u_soft, 0.8)
        else:
            unary_loss = 0.5 * 0.8 ** 2 * kl_rows(target, u_soft, 0.8) + 0.5 * kl_rows(target, u_soft, 1.0)
        selector_loss = selector_loss + unary_weight * unary_loss
    return selector_loss, top_ids, scores


def loss_rows(model, batch, embed, embed_norm, head, head_fp32, full, unary_weight,
              *, loss_mode="tv_accept", temps=DEFAULT_TEMPS, ce_weight=0.0, grad_checkpoint=False,
              teacher_bf16=False, deep_supervision_weight=0.0):
    ctx, mask, positions, ids, block_positions, predecessors, teacher = batch
    with torch.no_grad():
        embeds = embed_tokens(ids, embed, embed_norm)
        if teacher_bf16:
            target = softcap(F.linear(teacher, head).float())
        else:
            target = softcap(F.linear(teacher.float(), head_fp32))
    with torch.set_grad_enabled(full and torch.is_grad_enabled()):
        backbone_inputs = (ctx, mask, positions, embeds, block_positions)
        options = {"return_all_passes": True} if deep_supervision_weight else {}
        if grad_checkpoint and torch.is_grad_enabled():
            hidden = checkpoint(model.forward_backbone, *backbone_inputs, use_reentrant=False, **options)
        else:
            hidden = model.forward_backbone(*backbone_inputs, **options)
    intermediate = ()
    if deep_supervision_weight:
        hidden, intermediate = hidden
    loss_inputs = (target, head, predecessors, full, unary_weight, loss_mode, temps, ce_weight)
    loss, top_ids, scores = proposal_loss(model, hidden, *loss_inputs)
    if intermediate:
        aux_loss = sum(proposal_loss(model, h, *loss_inputs)[0] for h in intermediate) / len(intermediate)
        loss = loss + deep_supervision_weight * aux_loss
    return loss, target, top_ids, scores


@torch.no_grad()
def validate(model, anchors, indices, args, device, target_weights, weights):
    model.eval()
    sums = {}
    for start in range(0, len(indices), args.batch_size):
        batch = anchors.batch(indices[start:start + args.batch_size], args.ctx_len, device)
        loss, target, top_ids, scores = loss_rows(
            model, batch, *target_weights, args.stage == "full", args.unary_weight,
            loss_mode=args.loss_mode, temps=args.temps, ce_weight=args.ce_weight, teacher_bf16=args.teacher_bf16,
        )
        tgt_greedy = target.argmax(-1)
        drafted = top_ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        correct = drafted.eq(tgt_greedy)
        in_support = top_ids.eq(tgt_greedy.unsqueeze(-1)).any(-1)
        row_metrics = {
            "val_loss": (loss * weights).mean(-1),
            "greedy_acc_p0": correct[:, 0],
            "greedy_acc_mean": correct.float().mean(-1),
            "greedy_misses": (~correct).sum(-1),
            "greedy_misses_in_top16": (~correct & in_support).sum(-1),
            "pred_alpha_p1_t0": 1 + correct.float().cumprod(-1).sum(-1),
        }
        for label, temperature in (("t08", 0.8), ("t10", 1.0)):
            mass, overlap = support_overlap(target, top_ids, scores, temperature)
            row_metrics["overlap_" + label] = overlap.mean(-1)
            row_metrics["calib_gap_" + label] = (mass - overlap).mean(-1)
            row_metrics["pred_alpha_p1_" + label] = 1 + overlap.clamp_max(1.0).cumprod(-1).sum(-1)
            if label == "t08":
                row_metrics["top16_mass_t08"] = mass.mean(-1)
        for key, value in row_metrics.items():
            sums[key] = sums.get(key, 0) + value.sum(dtype=torch.float64)

    totals = dict(zip(sums, torch.stack(list(sums.values())).tolist()))
    misses = totals.pop("greedy_misses")
    in_top16 = totals.pop("greedy_misses_in_top16")
    metrics = {key: value / len(indices) for key, value in totals.items()}
    metrics["greedy_miss_in_top16_pct"] = 100 * in_top16 / misses if misses else 0.0
    model.train()
    return metrics


def lr_scale(step, steps, warmup):
    """Linear warmup and cosine decay for one-indexed optimizer steps."""
    if warmup and step <= warmup:
        return step / warmup
    # With no warmup, start the cosine at the first optimizer step.
    start = max(1, warmup)
    progress = (step - start) / max(1, steps - start)
    min_lr_scale = 0.1
    return min_lr_scale + (1 - min_lr_scale) * 0.5 * (1 + math.cos(math.pi * progress))


def parse_temps(value):
    try:
        temps = tuple(float(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated positive finite temperatures") from exc
    if any(not math.isfinite(temp) or temp <= 0 for temp in temps):
        raise argparse.ArgumentTypeError("expected comma-separated positive finite temperatures")
    return temps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Frozen target model")
    parser.add_argument("--dflash2-dir", type=Path, required=True, help="Initial draft or stock checkpoint for warm start")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("selector", "full"), required=True)
    parser.add_argument("--arch", choices=("dflash2", *LOOPED_ARCHS), default="dflash2")
    parser.add_argument("--block-size", type=int, choices=BLOCK_SIZES, help="Draft block width (default 8)")
    parser.add_argument("--window", type=int, choices=WINDOWS, help="Draft attention window (default 2048)")
    parser.add_argument("--loop-passes", type=int, choices=range(1, MAX_LOOP_PASSES + 1),
                        help="Recurrence passes (default 2 for adapter, 3 for looped_2l)")
    parser.add_argument("--mixer-rank", type=int, help="Cross-pass mixer bottleneck width (default 128)")
    parser.add_argument("--draft-loopcd-omega", type=float, help="Hidden contrast weight (default 0)")
    parser.add_argument("--deep-supervision-weight", type=float, default=0.0,
                        help="Training loss weight for mean intermediate exits in full-stage looped_2l")
    parser.add_argument("--freeze-base", action="store_true",
                        help="Train adapter mixer and selector projection with stock layers and codebooks frozen")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr-selector", type=float,
                        help="Defaults to 5e-5 for selector and 2e-5 for full. Set 0 for mixer-only adapter training.")
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-mixer", type=float, default=1e-3,
                        help="Learning rate for cross-pass mixer parameters in looped architectures")
    parser.add_argument("--warmup-frac", type=float, default=0.10, help="Fraction of training steps for LR warmup in either stage")
    parser.add_argument("--loss-mode", choices=("tv_accept", "kl"), default="tv_accept")
    parser.add_argument("--temps", type=parse_temps, default=DEFAULT_TEMPS,
                        help="Comma-separated temperatures for selector TV loss")
    parser.add_argument("--ce-weight", type=float, default=0.0, help="Weight of optional hard selector cross-entropy")
    codebooks = parser.add_mutually_exclusive_group()
    codebooks.add_argument("--freeze-codebooks", action="store_true", help="Train with fixed selector codebooks")
    codebooks.add_argument("--lr-codebook", type=float, help="Override selector learning rate for codebooks")
    parser.add_argument("--teacher-bf16", action="store_true", help="Compute the teacher head projection in BF16")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Recompute backbone activations during full-stage backward")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ctx-len", type=int, help="Context taps retained per anchor (default equals --window)")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-anchors", type=int, default=0, help="Fixed held-out anchors (0 evaluates all)")
    parser.add_argument("--pos-decay", type=float, default=0.85)
    parser.add_argument("--unary-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    checkpoint_config = args.dflash2_dir / "config.json"
    saved = {}
    if args.arch in LOOPED_ARCHS and checkpoint_config.is_file():
        saved = json.loads(checkpoint_config.read_text()).get("looped_config", {})
        if saved and saved.get("arch") != args.arch:
            parser.error("--arch must match the looped checkpoint")
    args.looped_checkpoint = bool(saved)
    if "mixer_rank" in saved and args.mixer_rank not in (None, saved["mixer_rank"]):
        parser.error("--mixer-rank must match the looped checkpoint")
    defaults = {"block_size": BLOCK, "window": WINDOW, "mixer_rank": 128, "draft_loopcd_omega": 0.0}
    if args.arch in LOOPED_ARCHS:
        defaults["loop_passes"] = 2 if args.arch == "looped_adapter" else 3
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, saved.get(name, default))
    if args.ctx_len is None:
        args.ctx_len = args.window
    if args.arch != "looped_2l" and (args.block_size != BLOCK or args.window != WINDOW):
        parser.error("Only --arch looped_2l supports a different block size or attention window")
    if args.arch == "dflash2" and (args.loop_passes is not None or args.draft_loopcd_omega or args.mixer_rank != 128):
        parser.error("Loop configuration requires a looped architecture")
    if args.freeze_base and args.arch != "looped_adapter":
        parser.error("--freeze-base requires --arch looped_adapter")
    if args.freeze_base and args.lr_codebook is not None:
        parser.error("--lr-codebook conflicts with --freeze-base")
    if args.mixer_rank < 1 or not math.isfinite(args.draft_loopcd_omega) or args.draft_loopcd_omega < 0:
        parser.error("--mixer-rank must be positive and --draft-loopcd-omega must be finite and nonnegative")
    if not math.isfinite(args.deep_supervision_weight) or args.deep_supervision_weight < 0:
        parser.error("--deep-supervision-weight must be finite and nonnegative")
    if args.deep_supervision_weight and (args.arch != "looped_2l" or args.stage != "full" or args.loop_passes < 2):
        parser.error("--deep-supervision-weight requires --arch looped_2l, --stage full, and --loop-passes >= 2")
    if args.lr_selector is None:
        args.lr_selector = 5e-5 if args.stage == "selector" else 2e-5
    if (min(args.batch_size, args.grad_accum, args.eval_every) < 1
            or min(args.steps, args.val_anchors, args.ctx_len, args.seed) < 0 or args.ctx_len > args.window):
        parser.error("Invalid step, batch, evaluation, context or seed argument")
    if args.lr_selector == 0 and not (args.freeze_base and args.stage == "full" and args.loop_passes > 1):
        parser.error("--lr-selector 0 requires full-stage frozen-base adapter training with at least two passes")
    floats = (args.val_frac, args.pos_decay, args.lr_selector, args.lr_backbone, args.lr_mixer, args.unary_weight)
    if (not all(map(math.isfinite, floats)) or not 0 < args.val_frac < 1 or not 0 < args.pos_decay <= 1
            or args.lr_selector < 0 or args.lr_backbone <= 0 or args.lr_mixer <= 0 or args.unary_weight < 0):
        parser.error("Invalid validation fraction, learning rate, position decay or unary weight")
    if args.lr_codebook is not None and (not math.isfinite(args.lr_codebook) or args.lr_codebook <= 0):
        parser.error("--lr-codebook must be finite and positive")
    if not math.isfinite(args.ce_weight) or args.ce_weight < 0:
        parser.error("--ce-weight must be finite and nonnegative")
    if not 0 <= args.warmup_frac <= 1:
        parser.error("--warmup-frac must be in [0, 1]")
    return args


def load_draft(args, device):
    if args.arch == "dflash2":
        return DFlash2DraftModel.from_checkpoint(args.dflash2_dir, device)
    model_class = LOOPED_ARCHS[args.arch]
    config = {name: getattr(args, name) for name in (
        "block_size", "window", "loop_passes", "mixer_rank", "draft_loopcd_omega",
    )}
    if args.looped_checkpoint:
        return model_class.from_checkpoint(args.dflash2_dir, device, **config)
    if args.arch == "looped_2l":
        return Looped2LDFlash2.from_dflash2_checkpoint(args.dflash2_dir, device, **config)
    return LoopedDFlash2Adapter(DFlash2DraftModel.from_checkpoint(args.dflash2_dir, device), **config)


def main():
    args = parse_args()
    source = args.dflash2_dir.resolve()
    latest = args.out_dir / "latest"
    if args.out_dir.resolve() == source:
        raise ValueError("--out-dir must differ from --dflash2-dir to preserve the initial checkpoint")
    if args.steps > 0 and latest.resolve() == source:
        raise ValueError("--out-dir/latest must differ from --dflash2-dir to preserve the initial checkpoint")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(args.seed)
    sequences = [seq for seq in load_sequences(args.data_dir) if seq.anchor_count(args.block_size)]
    if len(sequences) < 2:
        raise ValueError(f"Block size {args.block_size} requires at least two sequences with complete draft blocks")
    train_seqs, val_seqs = split_sequences(sequences, args.val_frac, args.seed)
    train, val = Anchors(train_seqs, args.block_size), Anchors(val_seqs, args.block_size)
    if 0 < args.val_anchors < len(val):
        val_indices = sorted(np.random.default_rng(args.seed).choice(len(val), args.val_anchors, replace=False))
    else:
        val_indices = range(len(val))
    print(f"train={len(train_seqs)} seqs, {len(train)} anchors; val={len(val_seqs)} seqs, "
          f"{len(val_indices)}/{len(val)} anchors", flush=True)
    model = load_draft(args, device)
    embed, norm, head = load_target_head_and_embed(args.model_dir, device)
    target_weights = (embed, norm, head, None if args.teacher_bf16 else head.float())
    position_weights = args.pos_decay ** torch.arange(args.block_size - 1, device=device, dtype=torch.float32)
    position_weights /= position_weights.mean()
    full = args.stage == "full"
    groups = configure_stage(
        model, args.stage, freeze_codebooks=args.freeze_codebooks, lr_codebook=args.lr_codebook,
        freeze_base=args.freeze_base, train_selector_projection=args.lr_selector > 0, lr_mixer=args.lr_mixer,
    )
    architecture_metrics = {} if args.arch == "dflash2" else {
        "arch": args.arch, "block_size": args.block_size, "gamma": args.block_size - 1,
        "window": args.window, "loop_passes": args.loop_passes,
    }
    for group in groups:
        default_lr = args.lr_mixer if group["name"] == "mixer" else (
            args.lr_backbone if group["name"] == "backbone" else args.lr_selector
        )
        group.setdefault("lr", default_lr)
    optimizer = torch.optim.AdamW(groups, foreach=False)
    base_rates = [g["lr"] for g in optimizer.param_groups]
    warmup = round(args.steps * args.warmup_frac)
    params = [p for group in groups for p in group["params"]]
    best = -math.inf
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    window_loss = torch.zeros((), device=device)
    window_seconds = 0.0
    last_progress = 0
    with (args.out_dir / "metrics.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            if step:
                step_start = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                scale = lr_scale(step, args.steps, warmup)
                for rate, group in zip(base_rates, optimizer.param_groups):
                    group["lr"] = scale * rate
                for _ in range(args.grad_accum):
                    indices = rng.integers(len(train), size=args.batch_size)
                    batch = train.batch(indices, args.ctx_len, device)
                    loss = loss_rows(
                        model, batch, *target_weights, full, args.unary_weight,
                        loss_mode=args.loss_mode, temps=args.temps, ce_weight=args.ce_weight,
                        grad_checkpoint=args.grad_checkpoint, teacher_bf16=args.teacher_bf16,
                        deep_supervision_weight=args.deep_supervision_weight,
                    )[0]
                    batch_loss = (loss * position_weights).mean() / args.grad_accum
                    batch_loss.backward()
                    window_loss.add_(batch_loss.detach())
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                report_progress = step % 50 == 0 or step == args.steps
                if report_progress:
                    window_steps = step - last_progress
                    train_loss = window_loss.item() / window_steps
                window_seconds += time.monotonic() - step_start
                if report_progress:
                    print(json.dumps({"stage": args.stage, "step": step, "train_loss": train_loss,
                                      "step/s": window_steps / window_seconds}, allow_nan=False), flush=True)
                    window_loss.zero_()
                    window_seconds = 0.0
                    last_progress = step
            if step % args.eval_every == 0 or step == args.steps:
                optimizer.zero_grad(set_to_none=True)
                metrics = validate(model, val, val_indices, args, device, target_weights, position_weights)
                score = metrics["pred_alpha_p1_t0"] + metrics["pred_alpha_p1_t08"] + metrics["pred_alpha_p1_t10"]
                if score > best:
                    model.save_checkpoint(args.out_dir, args.dflash2_dir)
                    best = score
                    improved = True
                else:
                    improved = False
                if step == args.steps and args.steps > 0:
                    model.save_checkpoint(latest, args.dflash2_dir)
                row = {"stage": args.stage, "step": step, "val_anchors": len(val_indices),
                       "score": score, "best": improved, "elapsed_s": time.monotonic() - start,
                       **architecture_metrics, **metrics}
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()


if __name__ == "__main__":
    main()
