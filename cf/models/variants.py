"""CFNet variant settings shared by the model and command line."""

MODEL_SPECS = {
    "CF-Full": dict(fragmentation=True),
    "CF-NoFrag": dict(fragmentation=False),
    "CF-NoBound": dict(bound_flux=False),
    "CF-WallAware": dict(wall_aware=True),
}

ATTENTION_MODES = ("none", "coarse", "axial", "full")
UPDATE_RULES = ("cf", "residual")


def variant_suffix(attention="none", attention_every=1, update="cf"):
    """Run-name suffix for non-default attention / update settings.

    Empty for the defaults, so the names of earlier runs do not change.
    attention_every only counts when an attention mode is active.
    """
    suffix = ""
    if attention != "none":
        suffix += "_attn-%s" % attention
        if int(attention_every) != 1:
            suffix += "_every%d" % int(attention_every)
    if update != "cf":
        suffix += "_%s" % update
    return suffix


def variant_kwargs(attention="none", attention_every=1, update="cf"):
    """CFNet keyword arguments for the non-default settings only."""
    kwargs = {}
    if attention != "none":
        kwargs["attention"] = attention
        if int(attention_every) != 1:
            kwargs["attention_every"] = int(attention_every)
    if update != "cf":
        kwargs["update"] = update
    return kwargs


def prepare_parameter_probe(model):
    """Make every structurally used weight of `model` receive gradient.

    The attention output projection starts at zero, which blocks the
    gradient of the query / key / value projections at initialisation. An
    effective-parameter count on a fresh model would report them as unused,
    so the probe copy gets a small random output projection instead. Never
    call this on a model that is going to be trained.
    """
    import torch

    block = getattr(model, "global_attention", None)
    if block is not None:
        with torch.no_grad():
            block.out.weight.normal_(std=0.1)
            block.out.bias.normal_(std=0.1)
    return model


def parameter_counts(hid, attention="none", update="cf", model="CF-WallAware",
                     cross_kernel=True, size=30, steps=2, seed=0):
    """Stored and effective parameter counts of one configuration.

    stored     every entry of every weight tensor.
    effective  entries with a nonzero gradient after `steps` steps on a
               random size x size grid with walls (cross-kernel corners and
               unused heads drop out), measured on a probe copy prepared by
               `prepare_parameter_probe`.
    """
    import torch
    import torch.nn.functional as F

    from cf.models.local_cf import CFNet

    generator = torch.Generator().manual_seed(seed)
    net = CFNet(hid=hid, cross_kernel=cross_kernel, **MODEL_SPECS[model],
                **variant_kwargs(attention, 1, update))
    stored = sum(p.numel() for p in net.parameters())
    prepare_parameter_probe(net)
    walk = (torch.rand(4, 1, size, size, generator=generator) > 0.3).float()
    marks = (torch.rand(4, 2, size, size, generator=generator) > 0.97).float() * walk
    target = (torch.rand(4, size, size, generator=generator) > 0.8).float()
    logits = net(torch.cat([walk, marks], dim=1), T=steps)
    F.binary_cross_entropy_with_logits(logits, target).backward()
    effective = sum(int(torch.count_nonzero(p.grad)) for p in net.parameters()
                    if p.grad is not None)
    return dict(hid=int(hid), attention=attention, update=update,
                stored=int(stored), effective=int(effective))


def closest_hid(target_stored, attention="none", update="cf", hid_range=range(2, 65),
                **kwargs):
    """Hidden width whose stored parameter count is closest to the target."""
    from cf.models.local_cf import CFNet

    def stored(hid):
        net = CFNet(hid=hid, cross_kernel=kwargs.get("cross_kernel", True),
                    **MODEL_SPECS[kwargs.get("model", "CF-WallAware")],
                    **variant_kwargs(attention, 1, update))
        return sum(p.numel() for p in net.parameters())

    return min(hid_range, key=lambda hid: (abs(stored(hid) - target_stored), hid))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(
        description="Print stored / effective parameter counts, to choose "
                    "equal-size comparisons.")
    ap.add_argument("--hid", nargs="+", type=int, default=[16])
    ap.add_argument("--attention", nargs="+", choices=ATTENTION_MODES,
                    default=list(ATTENTION_MODES))
    ap.add_argument("--update", nargs="+", choices=UPDATE_RULES, default=["cf"])
    ap.add_argument("--model", default="CF-WallAware", choices=sorted(MODEL_SPECS))
    ap.add_argument("--match-stored", type=int, default=None,
                    help="also print the hid with the closest stored count")
    args = ap.parse_args(argv)
    print("| hid | attention | update | stored | effective |")
    print("| --- | --- | --- | --- | --- |")
    for update in args.update:
        for attention in args.attention:
            hids = list(args.hid)
            if args.match_stored is not None:
                best = closest_hid(args.match_stored, attention, update,
                                   model=args.model)
                hids += [best] if best not in hids else []
            for hid in hids:
                row = parameter_counts(hid, attention, update, model=args.model)
                print("| %d | %s | %s | %d | %d |"
                      % (hid, attention, update, row["stored"], row["effective"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
