import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    # Smooth L1 approximation: sqrt((x - y)^2 + eps^2).
    # Aligns well with MAE evaluation metric while remaining differentiable.
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, target):
        return torch.sqrt((pred - target).pow(2) + self.eps2).mean()
