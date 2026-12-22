"""Tests for the global attention options and the residual update control.

Covers: exact conservation / non-negativity / wall masking with every
attention mode, unchanged default model (state_dict keys and outputs),
zero-initialised output projection, one-step global reach, the residual
update rule, the parameter-count helper and the run identity of
scripts/run_maze_hard.py.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts"))

import cf.train.loop as train_mod                               # noqa: E402
import run_maze_hard as rmh                                     # noqa: E402
from cf.models.local_cf import (CFNet, GlobalAttention,          # noqa: E402
                                sinusoidal_positions_2d)
from cf.models.variants import (parameter_counts,               # noqa: E402
                                prepare_parameter_probe, variant_suffix)

ATTENTION = ("coarse", "axial", "full")
LEGACY_KEYS = {"encoder.weight", "encoder.bias", "rate_net.0.weight",
               "rate_net.0.bias", "rate_net.2.weight", "rate_net.2.bias",
               "readout.weight", "readout.bias", "kernel_mask"}
BASE_HYPERPARAMS = dict(train_mod.HYPERPARAMS)


@pytest.fixture(autouse=True)
def restore_hyperparams():
    yield
    train_mod.HYPERPARAMS.clear()
    train_mod.HYPERPARAMS.update(BASE_HYPERPARAMS)


def random_mazes(seed=0, batch=3, height=30, width=30, wall_share=0.35):
    """(batch, 3, height, width) random grids: [walkable, start, goal]."""
    gen = torch.Generator().manual_seed(seed)
    walk = (torch.rand(batch, 1, height, width, generator=gen) > wall_share).float()
    marks = torch.zeros(batch, 2, height, width)
    for b in range(batch):
        free = walk[b, 0].nonzero()
        marks[b, 0, free[0, 0], free[0, 1]] = 1.0
        marks[b, 1, free[-1, 0], free[-1, 1]] = 1.0
    return torch.cat([walk, marks], dim=1)


def build(seed=0, **kwargs):
    torch.manual_seed(seed)
    return CFNet(hid=8, wall_aware=True, cross_kernel=True, **kwargs)


def randomize_attention(model, seed=1):
    """Random attention weights, so attention really changes the rates.

    Query and key weights stay small: large random scores saturate the
    softmax to a single key and hide the dependence on every other cell.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.global_attention.named_parameters():
            scale = 0.1 if name.startswith(("query", "key")) else 1.0
            p.copy_(scale * torch.randn(p.shape, generator=gen))
    return model


# ------------------------------------------------------------ invariants

@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("every", [1, 4])
def test_invariants_hold_with_attention(attention, every):
    model = randomize_attention(build(attention=attention, attention_every=every))
    x = random_mazes()
    wall = (x[:, 0:1] == 0).expand(-1, 8, -1, -1)
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        mass0 = c1 + 2.0 * c2
        assert mass0.sum() > 0
        for t in range(12):
            c1, c2, m, s, _ = model.step(x, c1, c2, t)
            assert torch.isfinite(c1).all() and torch.isfinite(c2).all()
            assert c1.min() >= 0.0 and c2.min() >= 0.0
            assert (c1[wall] == 0).all() and (c2[wall] == 0).all()
            mass = c1 + 2.0 * c2
            rel = (mass - mass0).abs().max() / mass0.abs().max()
            assert rel <= 1e-5, (t, float(rel))


@pytest.mark.parametrize("attention", ATTENTION)
def test_rollouts_pass_the_step_index(attention):
    """forward and logits_at agree with a manual loop that passes t."""
    model = randomize_attention(build(attention=attention, attention_every=3))
    x = random_mazes(batch=2)
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        for t in range(7):
            c1, c2, _, _, _ = model.step(x, c1, c2, t)
        manual = model.read(x, c1, c2)
        assert torch.equal(model(x, T=7), manual)
        assert torch.equal(model.logits_at(x, [4, 7])[7], manual)


def test_attention_every_skips_steps():
    model = randomize_attention(build(attention="full", attention_every=4))
    plain = build()
    plain.load_state_dict(model.state_dict(), strict=False)
    x = random_mazes(batch=1)
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        local = plain.rate_output(x, c1, c2)
        for t in (1, 2, 3, 5):
            assert torch.equal(model.rate_output(x, c1, c2, t), local)
        for t in (0, 4, 8):
            assert not torch.allclose(model.rate_output(x, c1, c2, t), local)


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("shape", [(30, 30), (10, 14), (7, 9)])
def test_attention_output_zero_on_walls_any_grid(attention, shape):
    """Any grid size works (coarse pads to a multiple of 3); masked cells
    get exactly zero and all-wall inputs stay finite."""
    torch.manual_seed(0)
    block = GlobalAttention(8, attention)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_()
        h = torch.randn(2, 8, *shape)
        free = (torch.rand(2, 1, *shape) > 0.4).float()
        free[1] = 0.0                                   # one all-wall sample
        delta = block(h * free, free)
    assert delta.shape == h.shape and torch.isfinite(delta).all()
    assert (delta[(free == 0).expand_as(delta)] == 0).all()
    assert delta[0].abs().sum() > 0


def test_coarse_tokens_ignore_wall_cells():
    """Values stored on wall cells never reach the block means."""
    torch.manual_seed(0)
    block = GlobalAttention(8, "coarse")
    with torch.no_grad():
        for p in block.parameters():
            p.normal_()
        h = torch.randn(1, 8, 12, 12)
        free = (torch.rand(1, 1, 12, 12) > 0.4).float()
        noisy = h + 5.0 * torch.randn_like(h) * (1.0 - free)
        assert torch.allclose(block(h, free), block(noisy, free), atol=1e-6)


def test_positions_are_fixed_and_distinct():
    table = sinusoidal_positions_2d(10, 10, 8)
    assert table.shape == (10, 10, 8) and not table.requires_grad
    flat = table.reshape(100, 8)
    assert torch.unique(flat, dim=0).shape[0] == 100
    assert sinusoidal_positions_2d(4, 5, 7).shape == (4, 5, 7)
    assert not any("position" in k for k in
                   build(attention="full").state_dict())


# -------------------------------------------- default model is unchanged

def test_attention_none_keeps_state_dict_keys_and_outputs():
    x = random_mazes()
    legacy = build(seed=3)
    explicit = build(seed=3, attention="none", attention_every=1, update="cf")
    assert set(legacy.state_dict()) == LEGACY_KEYS
    assert list(explicit.state_dict()) == list(legacy.state_dict())
    assert explicit.variant_options() == {}
    with torch.no_grad():
        assert torch.equal(legacy(x, T=6), explicit(x, T=6))
    # attention_every has no effect (and adds no identity) without attention
    assert build(seed=3, attention_every=4).variant_options() == {}


def test_invalid_options_are_rejected():
    for kwargs in (dict(attention="global"), dict(update="additive"),
                   dict(attention_every=0), dict(attention_every=1.5)):
        with pytest.raises(ValueError):
            CFNet(**kwargs)


@pytest.mark.parametrize("attention", ATTENTION)
def test_zero_initialised_projection_matches_local_model(attention):
    x = random_mazes()
    local = build(seed=5)
    model = build(seed=5, attention=attention)
    extra = set(model.state_dict()) - set(local.state_dict())
    assert extra == {"global_attention." + k for k in (
        "query.weight", "query.bias", "key.weight", "value.weight",
        "value.bias", "out.weight", "out.bias")}
    for key, value in local.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key
    assert model.global_attention.out.weight.abs().sum() == 0
    assert model.global_attention.out.bias.abs().sum() == 0
    with torch.no_grad():
        assert torch.equal(model(x, T=6), local(x, T=6))
    n_attention = sum(p.numel() for p in model.global_attention.parameters())
    assert n_attention == 4 * 8 * 8 + 3 * 8


@pytest.mark.parametrize("attention", ATTENTION)
def test_training_leaves_the_local_model(attention):
    """The zero output projection gets gradient; after one optimiser step
    the query / key / value projections get gradient too."""
    model = build(attention=attention)
    x = random_mazes()
    target = (torch.rand(3, 30, 30) > 0.8).float()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    F.binary_cross_entropy_with_logits(model(x, T=3), target).backward()
    block = model.global_attention
    assert block.out.weight.grad.abs().sum() > 0
    assert block.query.weight.grad.abs().sum() == 0
    opt.step()
    opt.zero_grad()
    F.binary_cross_entropy_with_logits(model(x, T=3), target).backward()
    for layer in (block.query, block.key, block.value, block.out):
        assert layer.weight.grad.abs().sum() > 0


# ---------------------------------------------------------- global reach

@pytest.mark.parametrize("attention", ("none",) + ATTENTION)
def test_one_step_reach(attention):
    """Changing the state at one free cell changes the rate output at a
    free cell far away after ONE step only with attention; the local model
    reaches exactly 2 cells."""
    model = build(attention=attention)
    if attention != "none":
        randomize_attention(model)
    x = random_mazes(batch=1, wall_share=0.2)
    x[0, 0, 4, :] = 1.0            # free row and column joining both cells
    x[0, 0, :, 24] = 1.0
    source, target = (4, 3), (26, 24)
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        bumped = c1.clone()
        bumped[0, :, source[0], source[1]] += 1.0
        change = (model.rate_output(x, bumped, c2)
                  - model.rate_output(x, c1, c2)).abs().amax(dim=(0, 1))
    rows = torch.arange(30)[:, None].expand(30, 30)
    cols = torch.arange(30)[None, :].expand(30, 30)
    far = ((rows - source[0]).abs() + (cols - source[1]).abs()) > 2
    assert change[source] > 0
    if attention == "none":
        assert change[far].max() == 0
    else:
        assert change[target] > 1e-6
        walls = x[0, 0] == 0
        assert change[far & ~walls].max() > 1e-6


# ------------------------------------------------------- residual update

@pytest.mark.parametrize("attention", ("none", "coarse"))
def test_residual_update_runs_and_breaks_conservation(attention):
    model = build(update="residual", attention=attention)
    assert model.variant_options()["update"] == "residual"
    x = random_mazes()
    wall = (x[:, 0:1] == 0).expand(-1, 8, -1, -1)
    c1, c2 = model.initial_state(x)
    mass0 = (c1 + 2.0 * c2).detach()
    c1, c2, d1, d2, g = model.step(x, c1, c2)
    assert g == 1.0 and torch.isfinite(c1).all() and torch.isfinite(c2).all()
    mass = c1 + 2.0 * c2
    # conservation is NOT guaranteed: one step already changes the mass
    assert (mass - mass0).abs().max() / mass0.abs().max() > 1e-3
    # positivity is not guaranteed either
    assert min(float(c1.detach().min()), float(c2.detach().min())) < 0.0
    # wall cells still hold nothing
    assert (c1[wall] == 0).all() and (c2[wall] == 0).all()
    target = (torch.rand(3, 30, 30) > 0.8).float()
    F.binary_cross_entropy_with_logits(model(x, T=4), target).backward()
    for name in ("encoder", "readout"):
        assert getattr(model, name).weight.grad.abs().sum() > 0
    assert model.rate_net[0].weight.grad.abs().sum() > 0
    # both halves of the last rate convolution are used (no dead head)
    assert (model.rate_net[2].bias.grad != 0).all()


def test_residual_update_shares_weights_with_cf():
    cf_model, residual = build(seed=2), build(seed=2, update="residual")
    assert list(cf_model.state_dict()) == list(residual.state_dict())
    for key, value in cf_model.state_dict().items():
        assert torch.equal(residual.state_dict()[key], value)
    x = random_mazes()
    with torch.no_grad():
        assert not torch.allclose(cf_model(x, T=3), residual(x, T=3))


def test_residual_update_trace_records_increments():
    model = build(update="residual", damping=True)
    x = random_mazes(batch=1)
    with torch.no_grad():
        c1, c2 = model.initial_state(x)
        _, trace = model.logits_at(x, [2], record=True)
        n1, n2, d1, d2, g = model.step(x, c1, c2)
    assert float(g) == pytest.approx(0.5)
    assert torch.allclose(trace["m"][0], d1) and torch.allclose(trace["s"][0], d2)
    assert torch.allclose(n1, c1 + d1) and torch.allclose(n2, c2 + d2)


# ------------------------------------------------------ parameter counts

def test_parameter_counts_hid16():
    base = parameter_counts(16)
    assert base["stored"] == 10177 and base["effective"] == 5889
    for attention in ATTENTION:
        row = parameter_counts(16, attention)
        assert row["stored"] == 10177 + 4 * 16 * 16 + 3 * 16
        # every attention weight is in use once the output projection is on
        assert row["effective"] == 5889 + 4 * 16 * 16 + 3 * 16
    assert parameter_counts(16, update="residual")["stored"] == 10177


def test_prepare_parameter_probe_only_touches_the_output_projection():
    model = build(attention="axial")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    prepare_parameter_probe(model)
    for key, value in model.state_dict().items():
        changed = not torch.equal(before[key], value)
        assert changed == key.startswith("global_attention.out."), key
    assert prepare_parameter_probe(build()) is not None    # no-op without


# ----------------------------------------------- run_maze_hard identity

def _fingerprint(**variant):
    model = rmh.make_model("CF-WallAware", 4, **variant)
    return train_mod._run_fingerprint(model, dict(lr=1e-3), 8, 0, 2.0)


def test_parse_args_attention_and_update_flags():
    args = rmh.parse_args([])
    assert (args.attention, args.attention_every, args.update) == ("none", 1, "cf")
    cfg = rmh.config_of(rmh.parse_args(
        ["--attention", "coarse", "--attention-every", "4",
         "--update", "residual"]))
    assert cfg["attention"] == "coarse" and cfg["attention_every"] == 4
    assert cfg["update"] == "residual"
    for bad in (["--attention", "global"], ["--update", "sum"],
                ["--attention-every", "0"]):
        with pytest.raises(SystemExit):
            rmh.parse_args(bad)


def test_default_identity_is_unchanged():
    assert variant_suffix() == ""
    assert variant_suffix("none", 4, "cf") == ""
    assert rmh.model_kw("CF-WallAware", 16) == dict(
        hid=16, cross_kernel=True, wall_aware=True)
    default = _fingerprint()
    assert set(default) == {"model_class", "param_shapes", "hyperparams",
                            "T", "seed", "pos_weight"}
    assert default == _fingerprint(attention="none", attention_every=1,
                                   update="cf")
    assert default == _fingerprint(attention_every=4)


def test_identity_differs_per_setting():
    variants = [dict(), dict(attention="coarse"), dict(attention="axial"),
                dict(attention="full"),
                dict(attention="coarse", attention_every=4),
                dict(update="residual"),
                dict(attention="coarse", update="residual")]
    suffixes = [variant_suffix(**v) for v in variants]
    assert len(set(suffixes)) == len(variants)
    assert suffixes[1] == "_attn-coarse" and suffixes[4] == "_attn-coarse_every4"
    assert suffixes[5] == "_residual"
    prints = [_fingerprint(**v) for v in variants]
    for i in range(len(prints)):
        for j in range(i + 1, len(prints)):
            assert prints[i] != prints[j], (variants[i], variants[j])
    assert rmh.model_kw("CF-WallAware", 16, "coarse", 4, "residual") == dict(
        hid=16, cross_kernel=True, wall_aware=True, attention="coarse",
        attention_every=4, update="residual")


def _tiny_data():
    from cf.data.maze_hard import MazeHardDataset
    from test_run_maze_hard import braid_row, corridor_row

    rows = [corridor_row(2), braid_row(6), corridor_row(12), braid_row(18)]
    return {k: MazeHardDataset(rows) for k in ("train", "val", "test")}


def _tiny_cfg(**over):
    cfg = dict(model="CF-WallAware", epochs=1, T_train=2, hid=4,
               T_candidates=[1, 2], max_minutes_per_seed=None, seeds=[0],
               out="unused", n_train=4, n_val=4, split_seed=0)
    cfg.update(over)
    return cfg


def test_run_seed_separates_and_guards_variants(tmp_path):
    data = _tiny_data()
    plain = rmh.run_seed("CF-WallAware", 0, _tiny_cfg(), data, tmp_path,
                         verbose=False)
    coarse = rmh.run_seed("CF-WallAware", 0, _tiny_cfg(attention="coarse"),
                          data, tmp_path, verbose=False)
    sparse = rmh.run_seed("CF-WallAware", 0,
                          _tiny_cfg(attention="coarse", attention_every=2),
                          data, tmp_path, verbose=False)
    residual = rmh.run_seed("CF-WallAware", 0, _tiny_cfg(update="residual"),
                            data, tmp_path, verbose=False)
    tags = [r["tag"] for r in (plain, coarse, sparse, residual)]
    assert tags == ["CF-WallAware_seed0", "CF-WallAware_seed0_attn-coarse",
                    "CF-WallAware_seed0_attn-coarse_every2",
                    "CF-WallAware_seed0_residual"]
    for tag in tags:
        assert (tmp_path / "checkpoints" / ("%s.ckpt.pt" % tag)).exists()
    n_attention = 4 * 4 * 4 + 3 * 4
    assert coarse["params_raw"] == plain["params_raw"] + n_attention
    assert coarse["params_effective"] == plain["params_effective"] + n_attention
    assert residual["params_raw"] == plain["params_raw"]
    assert (coarse["attention"], sparse["attention_every"],
            residual["update"]) == ("coarse", 2, "residual")
    assert plain["model_kw"] == dict(hid=4, cross_kernel=True, wall_aware=True)
    # a checkpoint copied under another setting's name is still refused:
    # the fingerprint carries the settings that leave the shapes unchanged
    ckpt = tmp_path / "checkpoints"
    (ckpt / "CF-WallAware_seed0_residual.ckpt.pt").unlink()
    saved = torch.load(str(ckpt / "CF-WallAware_seed0.ckpt.pt"),
                       map_location="cpu")
    saved["run_id"] = "CF-WallAware_seed0_residual"
    torch.save(saved, str(ckpt / "CF-WallAware_seed0_residual.ckpt.pt"))
    with pytest.raises(ValueError, match="fingerprint"):
        rmh.run_seed("CF-WallAware", 0, _tiny_cfg(update="residual"), data,
                     tmp_path, verbose=False)


def test_outputs_record_attention_and_update(tmp_path):
    import json

    data = _tiny_data()
    cfg = _tiny_cfg(attention="axial", attention_every=2, update="residual",
                    out=str(tmp_path))
    rec = rmh.run_seed("CF-WallAware", 0, cfg, data, tmp_path, verbose=False)
    runs = {rec["tag"]: rec}
    payload = rmh.build_payload(cfg, dict(train=4, val=4, test=4), runs,
                                rmh.aggregate_per_model(runs, ["CF-WallAware"]),
                                1.0)
    rj, sm = rmh.write_outputs(tmp_path, payload)
    loaded = json.loads(rj.read_text(encoding="utf-8"))
    for section in (loaded["config"], loaded["model"]):
        assert section["attention"] == "axial"
        assert section["attention_every"] == 2
        assert section["update"] == "residual"
    assert loaded["model"]["variants"]["CF-WallAware"]["attention"] == "axial"
    text = sm.read_text(encoding="utf-8")
    assert "Rate-network attention: axial, applied every 2 steps" in text
    assert "mass NOT conserved" in text
    # configs written before these options default to the local CF model
    old = rmh.build_payload(_tiny_cfg(), dict(train=4, val=4, test=4), {},
                            {}, 1.0)
    assert (old["config"]["attention"], old["config"]["attention_every"],
            old["config"]["update"]) == ("none", 1, "cf")
    assert "Rate-network attention: none" in rmh.render_summary(old)
