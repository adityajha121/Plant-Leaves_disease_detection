import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    # Smooth L1 approximation: sqrt((x - y)^2 + eps^2).
