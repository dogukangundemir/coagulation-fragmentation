"""CFNet variant settings shared by the model and command line."""

MODEL_SPECS = {
    "CF-Full": dict(fragmentation=True),
    "CF-NoFrag": dict(fragmentation=False),
    "CF-NoBound": dict(bound_flux=False),
    "CF-WallAware": dict(wall_aware=True),
}
