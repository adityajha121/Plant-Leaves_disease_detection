import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import pytest
from models import RRDBNet


# Run on CPU only — no GPU required
@pytest.fixture(params=[64, 96])
def width(request):
    return request.param


def test_output_shape(width):
    model = RRDBNet(num_feat=width, num_block=23, num_grow_ch=32, scale=4)
    model.eval()
    lr = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        sr = model(lr)
    assert sr.shape == (2, 3, 128, 128), f"Expected (2,3,128,128), got {sr.shape}"


def test_output_range(width):
    # Output should be in a reasonable range (no NaN, no extreme values)
    model = RRDBNet(num_feat=width, num_block=23, num_grow_ch=32, scale=4)
    model.eval()
    lr = torch.rand(1, 3, 32, 32) * 2 - 1   # [-1, 1] normalized input
    with torch.no_grad():
        sr = model(lr)
    assert not torch.isnan(sr).any(), "Output contains NaN"
    assert not torch.isinf(sr).any(), "Output contains Inf"
    assert sr.abs().max() < 10.0, f"Output values too large: {sr.abs().max()}"


def test_single_image_batch(width):
    model = RRDBNet(num_feat=width, num_block=23, num_grow_ch=32, scale=4)
    model.eval()
    lr = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        sr = model(lr)
    assert sr.shape == (1, 3, 128, 128)


def test_param_count():
    model_64 = RRDBNet(num_feat=64)
    model_96 = RRDBNet(num_feat=96)
    params_64 = sum(p.numel() for p in model_64.parameters())
    params_96 = sum(p.numel() for p in model_96.parameters())
    # Width 64: ~16.9M, width 96: ~25.6M
    assert 15e6 < params_64 < 18e6, f"Width-64 param count unexpected: {params_64}"
    assert 24e6 < params_96 < 27e6, f"Width-96 param count unexpected: {params_96}"
    assert params_96 > params_64, "Wider model should have more params"


def test_deterministic_eval():
    # Same input should give same output in eval mode
    model = RRDBNet(num_feat=64)
    model.eval()
    lr = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out1 = model(lr)
        out2 = model(lr)
    assert torch.allclose(out1, out2), "Model output not deterministic in eval mode"
