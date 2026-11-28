"""Parity and training tests for the recurrent DFlash2 pilot."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

if __package__:
    from . import model, train
    from .looped_model import CrossPassMixer, Looped2LDFlash2, LoopedDFlash2Adapter, rms_match_loopcd
else:
    import model
    import train
    from looped_model import CrossPassMixer, Looped2LDFlash2, LoopedDFlash2Adapter, rms_match_loopcd


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_stock(monkeypatch):
    monkeypatch.setattr(model, "HIDDEN", 32)
    monkeypatch.setattr(model, "INTERMEDIATE", 64)
    monkeypatch.setattr(model, "VOCAB", 64)
    stock = model.DFlash2DraftModel()
    enable_convolutions(stock.layers)
    return stock


def enable_convolutions(layers):
    with torch.no_grad():
        for layer in layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                conv.base_kernel[:, 0].fill_(0.75)
                conv.base_kernel[:, 1].fill_(0.125)


def backbone_inputs(width, block_size, dtype=torch.bfloat16, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(41)
    ctx_len = 13
    taps = torch.randn(2, ctx_len, 4, width, generator=rng, dtype=dtype, device=device)
    ctx_positions = torch.arange(ctx_len, device=device).expand(2, -1)
    ctx_mask = ctx_positions < torch.tensor([[2], [ctx_len]], device=device)
    embeds = torch.randn(2, block_size, width, generator=rng, dtype=dtype, device=device)
    block_positions = torch.arange(block_size, device=device) + torch.tensor([[2], [2051]], device=device)
    return taps, ctx_mask, ctx_positions, embeds, block_positions


@torch.no_grad()
def test_adapter_one_pass_is_bit_exact():
    stock = model.DFlash2DraftModel()
    enable_convolutions(stock.layers)
    inputs = backbone_inputs(model.HIDDEN, 8)
    adapter = LoopedDFlash2Adapter(stock, loop_passes=1)
    stock_hidden = stock.forward_backbone(*inputs)
    assert not torch.equal(stock_hidden, stock.norm(inputs[3])[:, 1:])
    assert (adapter.forward_backbone(*inputs) - stock_hidden).abs().max().item() == 0.0


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.parametrize("loop_passes", [2, 3])
@pytest.mark.parametrize("dtype,atol", [(torch.bfloat16, 0.0), (torch.float32, 1e-5)])
@torch.no_grad()
def test_cached_attention_matches_naive(block_size, loop_passes, dtype, atol):
    torch.manual_seed(79)
    attn = model.Attention(dtype=dtype)
    taps, ctx_mask, ctx_pos, x, block_pos = backbone_inputs(model.HIDDEN, block_size, dtype)
    ctx = taps[:, :, 0].contiguous()
    positions, visible, key_valid = model.attention_geometry(ctx_mask, ctx_pos, block_pos, model.WINDOW)
    cached = attn.project_kv(ctx, ctx_pos)
    for _ in range(loop_passes):
        expected = attn(x, ctx, positions, block_pos, visible, key_valid)
        actual = attn(x, None, None, block_pos, visible, key_valid, context_kv=cached)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
        x = x + expected


@torch.no_grad()
def test_adapter_two_passes_match_naive(tiny_stock):
    adapter = LoopedDFlash2Adapter(tiny_stock, draft_loopcd_omega=0.25)
    adapter.mixer.up.weight.fill_(0.05)
    taps, mask, ctx_pos, x, block_pos = backbone_inputs(32, 8)
    positions, visible, key_valid = model.attention_geometry(mask, ctx_pos, block_pos, model.WINDOW)
    ctx = tiny_stock.hidden_norm(model.linear(taps.flatten(-2), tiny_stock.fc))
    args = (ctx, positions, block_pos, visible, key_valid)
    h_0 = tiny_stock.layers[0](x, *args)
    h = h_0
    for layer in tiny_stock.layers[1:4]:
        h = layer(h, *args)
    previous = h
    h = adapter.mixer(h, h_0, 1, 0)
    for layer in tiny_stock.layers[1:4]:
        h = layer(h, *args)
    h = rms_match_loopcd(h, previous, 0.25)
    expected = tiny_stock.norm(tiny_stock.layers[4](h, *args))[:, 1:]
    actual = adapter.forward_backbone(taps, mask, ctx_pos, x, block_pos)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_mixer_starts_with_identity_and_full_step0_gradients():
    mixer = CrossPassMixer(32, rank=8)
    assert torch.count_nonzero(mixer.up.weight) == 0
    assert torch.count_nonzero(mixer.pass_embedding.weight) == 0
    assert torch.count_nonzero(mixer.remaining_embedding.weight) == 0
    h, h_0 = torch.randn(2, 8, 32), torch.randn(2, 8, 32)
    assert mixer(h, h_0, 0, 1) is h
    mixed = mixer(h, h_0, 1, 0)
    assert torch.equal(mixed, h)
    mixed.square().mean().backward()
    assert mixer.up.weight.grad.abs().max().item() > 0
    with torch.no_grad():
        mixer.up.weight.copy_(torch.randn_like(mixer.up.weight) * 0.1)
        mixer.pass_embedding.weight.copy_(torch.randn_like(mixer.pass_embedding.weight) * 0.1)
        mixer.remaining_embedding.weight.copy_(torch.randn_like(mixer.remaining_embedding.weight) * 0.1)
        mixed = mixer(h, h_0, 1, 1)
        assert not torch.equal(mixed, mixer(h, h_0 * -1, 1, 1))
        assert not torch.equal(mixed, mixer(h, h_0, 1, 0))
        assert not torch.equal(mixed, mixer(h, h_0, 2, 1))


@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 1e-6), (torch.bfloat16, 3e-3)])
def test_loopcd_preserves_per_token_rms(dtype, rtol):
    rng = torch.Generator().manual_seed(68)
    h = torch.randn(2, 7, 32, generator=rng, dtype=dtype)
    ref = torch.randn(2, 7, 32, generator=rng, dtype=dtype)
    assert rms_match_loopcd(h, ref, 0.0) is h
    assert rms_match_loopcd(h, None, 0.3) is h
    adjusted = rms_match_loopcd(h, ref, 0.3)
    assert adjusted.dtype == dtype
    assert not torch.equal(h, adjusted)
    torch.testing.assert_close(
        adjusted.float().square().mean(-1).sqrt(), h.float().square().mean(-1).sqrt(), rtol=rtol, atol=0,
    )
    zero = torch.zeros_like(h).requires_grad_()
    zero_adjusted = rms_match_loopcd(zero, zero, 0.3)
    assert torch.equal(zero_adjusted, zero)
    zero_adjusted.float().sum().backward()
    assert torch.isfinite(zero.grad).all()


def make_2l(**kwargs):
    return Looped2LDFlash2(hidden_dim=32, intermediate_dim=64, mixer_rank=8, **kwargs)


@pytest.mark.parametrize("loop_passes", [1, 2, 3, 6])
@pytest.mark.parametrize("block_size", [8, 16])
@torch.no_grad()
def test_2l_projects_context_once_and_reuses_tensors(tiny_stock, loop_passes, block_size):
    draft = make_2l(block_size=block_size, loop_passes=loop_passes, draft_loopcd_omega=0.3)
    enable_convolutions(draft.layers)
    inputs = backbone_inputs(32, block_size)
    with (
        patch.object(draft.layers[0].self_attn, "project_kv", wraps=draft.layers[0].self_attn.project_kv) as kv_0,
        patch.object(draft.layers[1].self_attn, "project_kv", wraps=draft.layers[1].self_attn.project_kv) as kv_1,
        patch.object(draft.layers[0], "forward", wraps=draft.layers[0].forward) as forward,
    ):
        final, earlier = draft.forward_backbone(*inputs, return_all_passes=True)
        for project in (kv_0, kv_1):
            assert project.call_count == 1 + loop_passes
            assert project.call_args_list[0].args[1] is inputs[2]
            assert all(call.args[1] is inputs[-1] for call in project.call_args_list[1:])
        cache = forward.call_args_list[0].kwargs["context_kv"]
        assert all(call.kwargs["context_kv"] is cache for call in forward.call_args_list)
    assert len(earlier) == loop_passes - 1
    assert all(states.shape == (2, block_size - 1, 32) for states in (final, *earlier))
    assert torch.equal(final, draft.forward_backbone(*inputs))
    if loop_passes == 1:
        draft.draft_loopcd_omega = 0
        assert torch.equal(final, draft.forward_backbone(*inputs))


def make_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "HIDDEN", 32)
    monkeypatch.setattr(train, "MASK_TOKEN_ID", 63)
    sequences = [(0, 20, 3), (20, 12, 3), (32, 24, 5)]
    rng = torch.Generator().manual_seed(92)
    taps = torch.randn(56, 4, 32, dtype=torch.bfloat16, generator=rng)
    taps.view(torch.int16).numpy().astype("<u2").tofile(tmp_path / "shard_0000.taps.bin")
    np.arange(56, dtype="<i4").tofile(tmp_path / "shard_0000.tokens.bin")
    meta = {
        "hidden": 32, "num_taps": 4, "num_tokens": 56, "num_seqs": len(sequences),
        "seqs": [dict(zip(("offset", "length", "prompt_len"), row)) for row in sequences],
    }
    (tmp_path / "shard_0000.meta.json").write_text(json.dumps(meta))
    return train.load_sequences(tmp_path), taps


@pytest.mark.parametrize("grad_checkpoint", [False, True])
def test_block16_training_and_validation(tiny_stock, tmp_path, monkeypatch, grad_checkpoint):
    sequences, taps = make_shards(tmp_path, monkeypatch)
    anchors = train.Anchors(sequences, block_size=16)
    assert len(anchors) == 6
    batch = anchors.batch([0, 2, 5], ctx_len=8, device="cpu")
    ctx, mask, positions, ids, block_positions, predecessors, teacher = batch
    assert block_positions[:, 0].tolist() == [3, 5, 8]
    assert ids[:, 0].tolist() == [3, 37, 40]
    assert (ids[:, 1:] == 63).all()
    assert torch.equal(predecessors, ids[:, :1] + torch.arange(15))
    assert torch.equal(teacher, taps[predecessors, -1])

    draft = make_2l(block_size=16, draft_loopcd_omega=0.25)
    enable_convolutions(draft.layers)
    train.configure_stage(draft, "full")
    rng = torch.Generator().manual_seed(37)
    embed = torch.randn(64, 32, dtype=torch.bfloat16, generator=rng)
    head = torch.randn(64, 32, dtype=torch.bfloat16, generator=rng) * 0.25
    weights = (embed, torch.ones(32), head, head.float())
    loss, target, cand_ids, cand_scores = train.loss_rows(
        draft, batch, *weights, True, 0.5, temps=(0.8,), deep_supervision_weight=0.3,
        grad_checkpoint=grad_checkpoint,
    )
    assert loss.shape == (3, 15)
    assert cand_ids.shape == cand_scores.shape == (3, 15, 16)
    assert torch.isfinite(loss).all()
    with torch.no_grad():
        base_loss, *_ = train.loss_rows(draft, batch, *weights, True, 0.5, temps=(0.8,))
        _, earlier = draft.forward_backbone(
            ctx, mask, positions, model.embed_tokens(ids, embed, weights[1]), block_positions,
            return_all_passes=True,
        )
        objectives = [
            train.proposal_loss(draft, h, target, head, predecessors, True, 0.5, "tv_accept", (0.8,), 0.0)[0]
            for h in earlier
        ]
        expected = base_loss + 0.3 * torch.stack(objectives).mean(0)
        torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    loss.mean().backward()
    for name, parameter in draft.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert draft.mixer.up.weight.grad.abs().max().item() > 0
    assert draft.fc.weight.grad.abs().max().item() > 0

    args = SimpleNamespace(batch_size=2, ctx_len=8, stage="full", unary_weight=0.5, teacher_bf16=True,
                           loss_mode="tv_accept", temps=(0.8,), ce_weight=0, deep_supervision_weight=0.3)
    metrics = train.validate(draft, anchors, list(range(6)), args, "cpu", (*weights[:3], None), torch.ones(15))
    for label in ("t0", "t08", "t10"):
        assert 1 <= metrics["pred_alpha_p1_" + label] <= 16


def test_block16_tv_accept_uses_fifteen_survival_terms():
    target = torch.zeros(1, 15, 32)
    ids = torch.arange(16).expand(1, 15, -1)
    scores = torch.zeros(1, 15, 16)
    expected = torch.full((1, 15), -sum(0.5 ** k for k in range(1, 16)) / 15)
    torch.testing.assert_close(train.tv_accept_rows(target, ids, scores, 1.0), expected)


@pytest.mark.parametrize("arch", ["dflash2", "looped_adapter", "looped_2l"])
@pytest.mark.parametrize("stage", ["selector", "full"])
def test_frozen_codebooks_stay_out_of_optimizer(tiny_stock, arch, stage):
    draft = {
        "dflash2": lambda: tiny_stock,
        "looped_adapter": lambda: LoopedDFlash2Adapter(tiny_stock),
        "looped_2l": make_2l,
    }[arch]()
    groups = train.configure_stage(draft, stage, freeze_codebooks=True)
    optimized = {id(p) for group in groups for p in group["params"]}
    for param in (draft.candidate_selector.predecessor_codebook, draft.candidate_selector.successor_codebook):
        assert not param.requires_grad and id(param) not in optimized
    projection = draft.candidate_selector.hidden_projection.weight
    assert projection.dtype == torch.float32 and id(projection) in optimized
    assert any(group["name"] == "selector" and id(projection) in {id(p) for p in group["params"]}
               for group in groups)


def test_adapter_freeze_base_only_trains_mixer_and_selector_projection(tiny_stock):
    draft = LoopedDFlash2Adapter(tiny_stock)
    groups = train.configure_stage(draft, "full", freeze_base=True, lr_mixer=1e-3)
    projection = tiny_stock.candidate_selector.hidden_projection.weight
    trainable = {id(projection), *(id(p) for p in draft.mixer.parameters())}
    assert {id(p) for p in draft.parameters() if p.requires_grad} == trainable
    assert {id(p) for group in groups for p in group["params"]} == trainable
    mixer_groups = [group for group in groups if group["name"] == "mixer"]
    assert mixer_groups and all(group["lr"] == 1e-3 for group in mixer_groups)
    hidden = draft.forward_backbone(*backbone_inputs(32, 8))
    hidden.float().square().mean().backward()
    assert draft.mixer.up.weight.grad.abs().max().item() > 0
    assert not any(p.grad is not None for p in tiny_stock.parameters())
    assert tiny_stock.fc.weight.dtype == torch.bfloat16


@torch.no_grad()
def test_warm_start_and_checkpoint_round_trip(tiny_stock, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"block_size": 8, "source": "stock"}))
    tiny_stock.save_checkpoint(tmp_path, tmp_path)
    draft = Looped2LDFlash2.from_dflash2_checkpoint(
        tmp_path, hidden_dim=32, intermediate_dim=64, block_size=16, window=4096,
        loop_passes=2, mixer_rank=7, draft_loopcd_omega=0.25,
    )
    for name, weight in draft.state_dict().items():
        if name.startswith("mixer."):
            continue
        assert torch.equal(weight, tiny_stock.state_dict()[name]), name
    assert torch.count_nonzero(draft.mixer.up.weight) == 0

    draft.float()
    draft.mixer.up.weight.fill_(0.125)
    output = tmp_path / "looped"
    draft.save_checkpoint(output, tmp_path)
    config = json.loads((output / "config.json").read_text())
    assert config["block_size"] == 16
    assert config["source"] == "stock"
    assert config["looped_config"] == draft.looped_config
    loaded = Looped2LDFlash2.from_checkpoint(output)
    assert all(tensor.dtype == torch.bfloat16 for tensor in loaded.state_dict().values())
    draft_bf16 = draft.to(torch.bfloat16)
    for name, weight in draft_bf16.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], weight, atol=0, rtol=0)
    inputs = backbone_inputs(32, 16)
    torch.testing.assert_close(loaded.forward_backbone(*inputs), draft_bf16.forward_backbone(*inputs), atol=0, rtol=0)

    args = train.parse_args([
        "--stage", "full", "--arch", "looped_2l", "--dflash2-dir", str(output),
        "--model-dir", "unused", "--out-dir", "unused", "--data-dir", "unused", "--loop-passes", "4",
    ])
    reloaded = train.load_draft(args, "cpu")
    assert reloaded.loop_passes == 4
    assert reloaded.block_size == 16 and reloaded.window == args.ctx_len == 4096
    assert reloaded.mixer_rank == 7 and reloaded.draft_loopcd_omega == 0.25


@torch.no_grad()
def test_adapter_checkpoint_round_trip(tiny_stock, tmp_path):
    draft = LoopedDFlash2Adapter(tiny_stock, mixer_rank=8)
    train.configure_stage(draft, "full", freeze_base=True)
    draft.mixer.up.weight.fill_(0.125)
    draft.save_checkpoint(tmp_path)
    restored = LoopedDFlash2Adapter.from_checkpoint(tmp_path)
    assert restored.looped_config == draft.looped_config
    assert all(tensor.dtype == torch.bfloat16 for tensor in restored.state_dict().values())
    draft_bf16 = draft.to(torch.bfloat16)
    inputs = backbone_inputs(32, 8)
    torch.testing.assert_close(restored.forward_backbone(*inputs), draft_bf16.forward_backbone(*inputs), atol=0, rtol=0)


@pytest.mark.parametrize("arch,block_size", [("looped_adapter", 8), ("looped_2l", 16)])
def test_training_entrypoint_saves_looped_checkpoints(tiny_stock, tmp_path, monkeypatch, arch, block_size):
    make_shards(tmp_path, monkeypatch)
    source = tmp_path / "stock"
    source.mkdir()
    (source / "config.json").write_text("{}")
    tiny_stock.save_checkpoint(source, source)
    if arch == "looped_2l":
        warm_start = Looped2LDFlash2.from_dflash2_checkpoint

        def warm_start_tiny(model_dir, device, **config):
            return warm_start(model_dir, device, hidden_dim=32, intermediate_dim=64, **config)

        monkeypatch.setattr(Looped2LDFlash2, "from_dflash2_checkpoint", staticmethod(warm_start_tiny))

    rng = torch.Generator().manual_seed(81)
    embed = torch.randn(64, 32, generator=rng, dtype=torch.bfloat16)
    head = torch.randn(64, 32, generator=rng, dtype=torch.bfloat16) * 0.25
    monkeypatch.setattr(train, "load_target_head_and_embed", lambda *_: (embed, torch.ones(32), head))
    output = tmp_path / "output"
    extra_args = (["--freeze-base", "--lr-selector", "0"] if arch == "looped_adapter"
                  else ["--deep-supervision-weight", "0.2"])
    monkeypatch.setattr("sys.argv", [
        "train.py", "--arch", arch, "--block-size", str(block_size), "--stage", "full",
        "--data-dir", str(tmp_path), "--model-dir", "unused", "--dflash2-dir", str(source),
        "--out-dir", str(output), "--steps", "2", "--batch-size", "2", "--val-anchors", "2",
        "--device", "cpu", "--ctx-len", "8", "--teacher-bf16", "--freeze-codebooks", *extra_args,
    ])
    train.main()

    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 2]
    assert all(row["gamma"] == block_size - 1 and row["arch"] == arch for row in rows)
    model_class = train.LOOPED_ARCHS[arch]
    best = model_class.from_checkpoint(output)
    latest = model_class.from_checkpoint(output / "latest")
    assert best.looped_config == latest.looped_config
    assert best.loop_passes == (2 if arch == "looped_adapter" else 3)
    assert best.block_size == block_size
    assert all(tensor.dtype == torch.bfloat16 for tensor in latest.state_dict().values())
    assert latest.mixer.up.weight.abs().max().item() > 0
    if arch == "looped_adapter":
        torch.testing.assert_close(
            latest.candidate_selector.hidden_projection.weight, tiny_stock.candidate_selector.hidden_projection.weight,
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("window", [4096, 8192])
@torch.no_grad()
def test_window_boundaries_and_empty_context_cached_kv(window):
    ctx_positions = torch.tensor([[0, 1, 2, 3, 4]])
    ctx_mask = torch.ones(1, 5, dtype=torch.bool)
    block_positions = torch.arange(16).unsqueeze(0) + (window + 2)
    _, visible, _ = model.attention_geometry(ctx_mask, ctx_positions, block_positions, window)
    # Token at position window+2 sees ctx positions > 2 (i.e. 3, 4), not 0, 1, 2.
    assert visible[0, 0, :5].tolist() == [False, False, False, True, True]
    assert visible[0, 2, :5].tolist() == [False, False, False, False, False]

    # Empty context (ctx_len == 0) with cached KV.
    draft = make_2l(block_size=16, window=window, loop_passes=2)
    empty_taps = torch.empty(1, 0, 4, 32, dtype=torch.bfloat16)
    empty_mask = torch.empty(1, 0, dtype=torch.bool)
    empty_pos = torch.empty(1, 0, dtype=torch.long)
    embeds = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    bpos = torch.arange(16).unsqueeze(0)
    out = draft.forward_backbone(empty_taps, empty_mask, empty_pos, embeds, bpos)
    assert out.shape == (1, 15, 32) and torch.isfinite(out).all()


def test_loopcd_edge_gradients_and_cli_guards():
    h_zero = torch.zeros(2, 7, 32, requires_grad=True)
    h_ref = torch.randn(2, 7, 32, requires_grad=True)
    y = rms_match_loopcd(h_zero, h_ref, 0.25)
    y.sum().backward()
    assert torch.isfinite(h_zero.grad).all() and torch.isfinite(h_ref.grad).all()

    h_last = torch.ones(2, 7, 32, requires_grad=True)
    h_ref2 = torch.full((2, 7, 32), 5.0, requires_grad=True)
    # contrasted = 1 + 0.25 * (1 - 5) == 0
    y2 = rms_match_loopcd(h_last, h_ref2, 0.25)
    y2.sum().backward()
    assert torch.isfinite(h_last.grad).all() and torch.isfinite(h_ref2.grad).all()

    base_argv = ["--stage", "full", "--arch", "looped_2l", "--dflash2-dir", "u", "--model-dir", "u",
                 "--out-dir", "u", "--data-dir", "u"]
    with pytest.raises(SystemExit):
        train.parse_args([*base_argv, "--loop-passes", "1", "--deep-supervision-weight", "0.2"])
    with pytest.raises(SystemExit):
        train.parse_args([*base_argv, "--draft-loopcd-omega", "-0.1"])


def test_grad_checkpoint_exact_gradient_parity(tiny_stock, tmp_path, monkeypatch):
    sequences, _ = make_shards(tmp_path, monkeypatch)
    anchors = train.Anchors(sequences, block_size=16)
    batch = anchors.batch([0, 2], ctx_len=8, device="cpu")
    rng = torch.Generator().manual_seed(11)
    embed = torch.randn(64, 32, dtype=torch.bfloat16, generator=rng)
    head = torch.randn(64, 32, dtype=torch.bfloat16, generator=rng) * 0.25
    weights = (embed, torch.ones(32), head, head.float())

    draft_a = make_2l(block_size=16, loop_passes=3, draft_loopcd_omega=0.2)
    enable_convolutions(draft_a.layers)
    with torch.no_grad():
        draft_a.mixer.up.weight.fill_(0.05)
    draft_b = make_2l(block_size=16, loop_passes=3, draft_loopcd_omega=0.2)
    draft_b.load_state_dict(draft_a.state_dict())
    train.configure_stage(draft_a, "full")
    train.configure_stage(draft_b, "full")

    train.loss_rows(draft_a, batch, *weights, True, 0.5, temps=(0.8,), deep_supervision_weight=0.2,
                    grad_checkpoint=False)[0].mean().backward()
    train.loss_rows(draft_b, batch, *weights, True, 0.5, temps=(0.8,), deep_supervision_weight=0.2,
                    grad_checkpoint=True)[0].mean().backward()
    for (name, pa), (_, pb) in zip(draft_a.named_parameters(), draft_b.named_parameters()):
        torch.testing.assert_close(pb.grad, pa.grad, atol=1e-6, rtol=1e-5, msg=name)
