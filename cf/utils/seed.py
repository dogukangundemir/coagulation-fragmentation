"""Deterministic seeding for every run (reproducibility rule R8)."""
import numpy as np
import torch


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
