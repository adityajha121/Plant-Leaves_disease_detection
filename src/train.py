import os
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import PairedSRDataset
from models import RRDBNet
from losses import CharbonnierLoss
from utils import EMA, cosine_lr, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",     required=True, help="Path to data/ directory")
    p.add_argument("--save_path",    required=True, help="Where to save the checkpoint")
    p.add_argument("--seed",         type=int, default=42)

    p.add_argument("--num_feat",     type=int, default=64,
                   help="Channel width: 64 (standard) or 96 (wider variant)")
    p.add_argument("--num_block",    type=int, default=23)
    p.add_argument("--num_grow_ch",  type=int, default=32)

    p.add_argument("--total_iters",  type=int, default=25000)
    p.add_argument("--warmup_iters", type=int, default=500)
    p.add_argument("--batch_size",   type=int, default=32)
    p.add_argument("--accum_steps",  type=int, default=2)
    p.add_argument("--lr_peak",      type=float, default=2e-4)
    p.add_argument("--lr_min",       type=float, default=1e-6)

    p.add_argument("--rgb_perm_prob", type=float, default=0.3)
    p.add_argument("--ema_decay",     type=float, default=0.999)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--log_every",     type=int, default=200)

    return p.parse_args()
