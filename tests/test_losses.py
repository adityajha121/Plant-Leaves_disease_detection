import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import pytest
from losses import CharbonnierLoss
from utils import cosine_lr, EMA
from models import RRDBNet


# CharbonnierLoss tests

def test_charbonnier_zero_loss():
    # Identical pred and target should give near-zero loss (only eps contributes)
    loss_fn = CharbonnierLoss(eps=1e-3)
    x = torch.ones(2, 3, 8, 8)
    loss = loss_fn(x, x)
    assert loss.item() < 1e-2, f"Loss on identical tensors too high: {loss.item()}"


def test_charbonnier_positive():
    loss_fn = CharbonnierLoss(eps=1e-3)
    pred   = torch.zeros(2, 3, 8, 8)
    target = torch.ones(2, 3, 8, 8)
    loss = loss_fn(pred, target)
    assert loss.item() > 0, "Charbonnier loss should be positive for non-equal inputs"


def test_charbonnier_less_than_l1():
    # Charbonnier >= L1 is false; they're comparable.
    # But Charbonnier(x, y) ≈ L1(x, y) for large differences.
    loss_fn = CharbonnierLoss(eps=1e-3)
    l1_fn = torch.nn.L1Loss()
    pred   = torch.zeros(4, 3, 16, 16)
    target = torch.ones(4, 3, 16, 16)
    charb = loss_fn(pred, target)
    l1    = l1_fn(pred, target)
    # For diff=1 and eps=1e-3, sqrt(1 + 1e-6) ≈ 1.0000005 ≈ L1
    assert abs(charb.item() - l1.item()) < 0.01


def test_charbonnier_gradient_exists():
    loss_fn = CharbonnierLoss(eps=1e-3)
    pred = torch.zeros(1, 3, 8, 8, requires_grad=True)
    target = torch.ones(1, 3, 8, 8)
    loss = loss_fn(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()


def test_charbonnier_smooth_at_zero():
    # Unlike L1, Charbonnier should have a non-zero gradient at exactly zero difference
    # because of the eps term. This prevents the kink that L1 has at zero.
    loss_fn = CharbonnierLoss(eps=1e-3)
    pred = torch.zeros(1, 1, 1, 1, requires_grad=True)
    target = torch.zeros(1, 1, 1, 1)
    loss = loss_fn(pred, target)
    loss.backward()
    # Gradient at zero diff = (0) / sqrt(0 + eps^2) = 0
    # Actually at zero the gradient IS zero — it's smooth not undefined
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()


# cosine_lr tests

def test_cosine_lr_warmup_start():
    lr = cosine_lr(step=0, total=25000, lr_max=2e-4, lr_min=1e-6, warmup=500)
    # At step 0 warmup gives lr_max * 1/500
    expected = 2e-4 * (1 / 500)
    assert abs(lr - expected) < 1e-9


def test_cosine_lr_warmup_end():
    lr = cosine_lr(step=500, total=25000, lr_max=2e-4, lr_min=1e-6, warmup=500)
    assert abs(lr - 2e-4) < 1e-8, f"LR at end of warmup should be lr_max, got {lr}"


def test_cosine_lr_end():
    lr = cosine_lr(step=25000, total=25000, lr_max=2e-4, lr_min=1e-6, warmup=500)
    assert abs(lr - 1e-6) < 1e-9, f"LR at end should be lr_min, got {lr}"


def test_cosine_lr_monotonic_decay():
    lrs = [cosine_lr(step=s, total=25000, lr_max=2e-4, lr_min=1e-6, warmup=500)
           for s in range(500, 25001, 500)]
    for i in range(len(lrs) - 1):
        assert lrs[i] >= lrs[i+1], f"LR not monotonically decreasing at step {i}"


# EMA tests

def test_ema_shadow_keys_match_model():
    model = RRDBNet(num_feat=64)
    ema = EMA(model, max_decay=0.999)
    float_keys = {k for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    assert set(ema.shadow.keys()) == float_keys


def test_ema_decay_warmup():
    model = RRDBNet(num_feat=64)
    ema = EMA(model, max_decay=0.999)
    # At step 0 decay should be low
    assert ema.decay < 0.5
    for _ in range(1000):
        ema.update(model)
    # After many steps decay should approach max_decay
    assert ema.decay > 0.99


def test_ema_shadow_changes_after_update():
    model = RRDBNet(num_feat=64)
    ema = EMA(model, max_decay=0.999)
    before = {k: v.clone() for k, v in ema.shadow.items()}
    # Modify model weights
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    ema.update(model)
    # At least one key should have changed
    changed = any(not torch.allclose(ema.shadow[k], before[k]) for k in before)
    assert changed, "EMA shadow did not change after model weight update"
