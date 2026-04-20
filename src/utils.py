import math
import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, lr_max, lr_min=1e-6, warmup=500):
    # Linear warmup for the first `warmup` steps, then cosine decay to lr_min.
    if step < warmup:
        return lr_max * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))


class EMA:
    # Exponential moving average of model parameters.
    # Standard warmup formula: decay = min(max_decay, (1 + step) / (10 + step)).
    def __init__(self, model, max_decay=0.999):
        self.max_decay = max_decay
        self.step = 0
        self.shadow = {
