"""DFlash2 draft backbones with shared weights and context projections across passes."""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

if __package__:
    from .model import (
        BLOCK, HIDDEN, INTERMEDIATE, NUM_TAPS, WINDOW, CandidateSelector,
        DFlash2DraftModel, DraftLayer, DraftModel, RMSNorm, attention_geometry, linear,
    )
else:
    from model import (
        BLOCK, HIDDEN, INTERMEDIATE, NUM_TAPS, WINDOW, CandidateSelector,
        DFlash2DraftModel, DraftLayer, DraftModel, RMSNorm, attention_geometry, linear,
    )

MAX_LOOP_PASSES = 6
BLOCK_SIZES = (8, 16)
WINDOWS = (2048, 4096, 8192)


class CrossPassMixer(nn.Module):
    def __init__(self, hidden_dim, rank=128, **factory):
        super().__init__()
        self.norm = RMSNorm(hidden_dim, **factory)
        self.down = nn.Linear(2 * hidden_dim, rank, bias=False, **factory)
        self.pass_embedding = nn.Embedding(MAX_LOOP_PASSES, rank, **factory)
        self.remaining_embedding = nn.Embedding(MAX_LOOP_PASSES, rank, **factory)
        self.up = nn.Linear(rank, hidden_dim, bias=False, **factory)
        # Zero-init pass embeddings so unseen pass counts degrade gracefully, and
        # zero-init up.weight so step 0 starts at exact identity with full-strength
        # per-channel gradients (no scalar gate bottleneck under BF16 rounding).
        nn.init.zeros_(self.pass_embedding.weight)
        nn.init.zeros_(self.remaining_embedding.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, h, h_0, pass_index, remaining_passes):
        if pass_index == 0:
            return h
        features = linear(torch.cat((self.norm(h), self.norm(h_0)), dim=-1), self.down)
        features = features + self.pass_embedding.weight[pass_index].to(h.dtype)
        features = features + self.remaining_embedding.weight[remaining_passes].to(h.dtype)
        update = linear(F.silu(features), self.up)
        return h + update.to(h.dtype)


def rms_match_loopcd(h_last, h_ref, omega):
    """Apply hidden-state contrast and preserve the last pass's per-token RMS."""
    if omega == 0.0 or h_ref is None:
        return h_last
    last = h_last.float()
    contrasted = last + omega * (last - h_ref.float())
    width_scale = math.sqrt(last.shape[-1])
    last_rms = torch.linalg.vector_norm(last, dim=-1, keepdim=True) / width_scale
    contrasted_rms = torch.linalg.vector_norm(contrasted, dim=-1, keepdim=True) / width_scale
    return (contrasted * (last_rms / contrasted_rms.clamp_min(1e-6))).to(h_last.dtype)


class LoopedDraftModel(DraftModel):
    def _configure_loop(self, block_size, window, loop_passes, mixer_rank, draft_loopcd_omega, hidden_dim,
                        **factory):
        if block_size not in BLOCK_SIZES or window not in WINDOWS:
            raise ValueError(f"Unsupported block size ({block_size}) or window ({window})")
        if not 1 <= loop_passes <= MAX_LOOP_PASSES or mixer_rank < 1 or not math.isfinite(draft_loopcd_omega) or draft_loopcd_omega < 0:
            raise ValueError("Invalid loop passes, mixer rank, or LoopCD omega")
        self.block_size = block_size
        self.gamma = block_size - 1
        self.window = window
        self.loop_passes = loop_passes
        self.mixer_rank = mixer_rank
        self.draft_loopcd_omega = draft_loopcd_omega
        self.mixer = CrossPassMixer(hidden_dim, mixer_rank, **factory)

    def _run_core(self, layers, x, ctx, ctx_positions, block_positions, visible, key_valid,
                  return_intermediate=False):
        # Keep one compact K/V pair per core layer and reuse it at every pass.
        cached = tuple(layer.self_attn.project_kv(ctx, ctx_positions) for layer in layers)
        h_0 = x
        intermediate = []
        previous = None
        for pass_index in range(self.loop_passes):
            x = self.mixer(x, h_0, pass_index, self.loop_passes - pass_index - 1)
            for layer, context_kv in zip(layers, cached):
                x = layer(x, None, None, block_positions, visible, key_valid, context_kv=context_kv)
            if pass_index < self.loop_passes - 1:
                previous = x
                if return_intermediate:
                    intermediate.append(x)
        return rms_match_loopcd(x, previous, self.draft_loopcd_omega), intermediate

    @property
    def looped_config(self):
        return {
            "arch": self.arch,
            "block_size": self.block_size,
            "window": self.window,
            "loop_passes": self.loop_passes,
            "mixer_rank": self.mixer_rank,
            "draft_loopcd_omega": self.draft_loopcd_omega,
        }

    def save_checkpoint(self, out_dir, source_config_dir=None):
        root = Path(out_dir)
        config = {}
        if source_config_dir is not None:
            config = json.loads((Path(source_config_dir) / "config.json").read_text())
        config["block_size"] = self.block_size
        config["looped_config"] = self.looped_config
        root.mkdir(parents=True, exist_ok=True)
        tensors = {name: value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                   for name, value in self.state_dict().items()}
        weights_path = root / "model.safetensors"
        config_path = root / "config.json"
        weights_tmp = weights_path.with_suffix(".safetensors.part")
        config_tmp = config_path.with_suffix(".json.part")
        save_file(tensors, weights_tmp, metadata={"format": "pt"})
        config_tmp.write_text(json.dumps(config, indent=2) + "\n")
        weights_tmp.replace(weights_path)
        config_tmp.replace(config_path)

    @classmethod
    def from_checkpoint(cls, model_dir, device="cpu", **config_overrides):
        root = Path(model_dir)
        config = json.loads((root / "config.json").read_text()).get("looped_config", {})
        if config.pop("arch", None) != cls.arch:
            raise ValueError(f"Expected a {cls.arch} checkpoint at {root}")
        model = cls(device="meta", **(config | config_overrides))
        weights = load_file(root / "model.safetensors", device=str(device))
        model.load_state_dict(weights, strict=True, assign=True)
        return model


class LoopedDFlash2Adapter(LoopedDraftModel):
    """Stock DFlash2 with recurrence on layers 1 through 3."""

    arch = "looped_adapter"

    def __init__(self, base=None, *, block_size=BLOCK, window=WINDOW, loop_passes=2,
                 mixer_rank=128, draft_loopcd_omega=0.0, device=None, dtype=torch.bfloat16):
        super().__init__()
        if block_size != BLOCK or window != WINDOW:
            raise ValueError(f"The stock adapter requires block size {BLOCK} and window {WINDOW}")
        self.base = DFlash2DraftModel(device=device, dtype=dtype) if base is None else base
        weight = self.base.fc.weight
        self._configure_loop(block_size, window, loop_passes, mixer_rank, draft_loopcd_omega,
                             weight.shape[0], device=weight.device, dtype=weight.dtype)

    @property
    def candidate_selector(self):
        return self.base.candidate_selector

    def forward_backbone(self, ctx_taps, ctx_mask, ctx_positions, block_embeds, block_positions):
        if self.loop_passes == 1:
            # Preserve the stock GEMM shapes and rounding exactly for the control.
            return self.base.forward_backbone(ctx_taps, ctx_mask, ctx_positions, block_embeds, block_positions)
        positions, visible, key_valid = attention_geometry(ctx_mask, ctx_positions, block_positions, self.window)
        ctx = self.base.hidden_norm(linear(ctx_taps.flatten(-2), self.base.fc))
        prelude, *core, coda = self.base.layers
        x = prelude(block_embeds, ctx, positions, block_positions, visible, key_valid)
        x, _ = self._run_core(core, x, ctx, ctx_positions, block_positions, visible, key_valid)
        x = coda(x, ctx, positions, block_positions, visible, key_valid)
        return self.base.norm(x)[:, 1:].contiguous()


class Looped2LDFlash2(LoopedDraftModel):
    """Configurable recurrent DFlash2 core with optional intermediate exit states."""

    arch = "looped_2l"

    def __init__(self, *, block_size=BLOCK, window=WINDOW, num_core_layers=2, loop_passes=3,
                 hidden_dim=HIDDEN, intermediate_dim=INTERMEDIATE, mixer_rank=128,
                 draft_loopcd_omega=0.0, device=None, dtype=torch.bfloat16):
        super().__init__()
        if hidden_dim < 16 or hidden_dim % 16 or min(intermediate_dim, num_core_layers) < 1:
            raise ValueError("Expected a hidden dimension divisible by 16 and positive MLP width and layer count")
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        factory = {"device": device, "dtype": dtype}
        self._configure_loop(block_size, window, loop_passes, mixer_rank, draft_loopcd_omega, hidden_dim, **factory)
        self.fc = nn.Linear(NUM_TAPS * hidden_dim, hidden_dim, bias=False, **factory)
        self.hidden_norm = RMSNorm(hidden_dim, **factory)
        self.norm = RMSNorm(hidden_dim, **factory)
        self.layers = nn.ModuleList(
            DraftLayer(hidden_dim=hidden_dim, intermediate_dim=intermediate_dim, **factory)
            for _ in range(num_core_layers)
        )
        self.candidate_selector = CandidateSelector(hidden_dim=hidden_dim, **factory)

    @property
    def looped_config(self):
        return {
            **super().looped_config,
            "num_core_layers": len(self.layers),
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
        }

    def forward_backbone(self, ctx_taps, ctx_mask, ctx_positions, block_embeds, block_positions,
                         *, return_all_passes=False):
        """Return final hidden states, optionally paired with normalized earlier exits in pass order."""
        if block_embeds.shape[1] != self.block_size or block_positions.shape[-1] != self.block_size:
            raise ValueError(f"Expected a block of {self.block_size} tokens")
        _, visible, key_valid = attention_geometry(ctx_mask, ctx_positions, block_positions, self.window)
        ctx = self.hidden_norm(linear(ctx_taps.flatten(-2), self.fc))
        x, intermediate = self._run_core(
            self.layers, block_embeds, ctx, ctx_positions, block_positions, visible, key_valid, return_all_passes,
        )
        final = self.norm(x)[:, 1:].contiguous()
        if return_all_passes:
            return final, tuple(self.norm(h)[:, 1:].contiguous() for h in intermediate)
        return final

    @classmethod
    def from_dflash2_checkpoint(cls, model_dir, device="cpu", **config):
        """Initialize shape-compatible modules from the stock checkpoint."""
        source = DFlash2DraftModel.from_checkpoint(model_dir, device="cpu")
        model = cls(device=device, **config)
        pairs = [(getattr(model, name), getattr(source, name))
                 for name in ("fc", "hidden_norm", "norm", "candidate_selector")]
        for destination, original in (*pairs, *zip(model.layers, source.layers)):
            destination_state = destination.state_dict()
            original_state = original.state_dict()
            if destination_state.keys() == original_state.keys() and all(
                tensor.shape == original_state[name].shape for name, tensor in destination_state.items()
            ):
                destination.load_state_dict(original_state)
        return model
