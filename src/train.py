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


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # Data
    train_ds = PairedSRDataset(
        lr_dir=os.path.join(args.data_dir, "train_Low_Resolution"),
        hr_dir=os.path.join(args.data_dir, "train_High_Resolution"),
        augment=True,
        rgb_perm_prob=args.rgb_perm_prob,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    print(f"Training pairs: {len(train_ds)}")

    # Model
    model = RRDBNet(
        num_feat=args.num_feat,
        num_block=args.num_block,
        num_grow_ch=args.num_grow_ch,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: RRDBNet(num_feat={args.num_feat}) params: {n_params / 1e6:.2f}M")

    # Optimizer, loss, EMA
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr_peak, betas=(0.9, 0.99)
    )
    loss_fn = CharbonnierLoss(eps=1e-3)
    ema = EMA(model, max_decay=args.ema_decay)

    # Training loop
    model.train()
    loader_iter = iter(train_loader)
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    step = 0

    while step < args.total_iters:
        try:
            lr_img, hr_img = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            lr_img, hr_img = next(loader_iter)

        lr_img = lr_img.to(device, non_blocking=True)
        hr_img = hr_img.to(device, non_blocking=True)

        # BF16 mixed precision (Ampere or newer required)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            sr = model(lr_img)
            loss = loss_fn(sr, hr_img) / args.accum_steps
        loss.backward()
        running_loss += loss.item() * args.accum_steps

        # Gradient accumulation
        if (step + 1) % args.accum_steps == 0 or step == args.total_iters - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            lr_now = cosine_lr(
                step, args.total_iters, args.lr_peak, args.lr_min, args.warmup_iters
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)

        step += 1

        if step % args.log_every == 0:
            elapsed = time.time() - t_start
            eta = elapsed / step * (args.total_iters - step)
            avg_loss = running_loss / args.log_every
            running_loss = 0.0
            lr_now = cosine_lr(
                step, args.total_iters, args.lr_peak, args.lr_min, args.warmup_iters
            )
            print(
                f"[step {step:>5d}/{args.total_iters}]  "
                f"loss={avg_loss:.4f}  lr={lr_now:.2e}  "
                f"ema_decay={ema.decay:.4f}  eta={eta / 60:.1f}m"
            )

    # Save final checkpoint with EMA shadow weights
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "ema_shadow":  ema.shadow,
        "num_feat":    args.num_feat,
        "num_block":   args.num_block,
        "num_grow_ch": args.num_grow_ch,
        "seed":        args.seed,
        "total_iters": args.total_iters,
    }, args.save_path)

    total_minutes = (time.time() - t_start) / 60
    print(f"\nSaved checkpoint to {args.save_path}")
    print(f"Total training time: {total_minutes:.1f}m")


if __name__ == "__main__":
    main()
