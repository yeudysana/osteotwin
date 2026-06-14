from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR


def cosine_scheduler(optimizer: Optimizer, total_steps: int) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
