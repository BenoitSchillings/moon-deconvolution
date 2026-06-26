#!/usr/bin/env python3
"""
One long, properly-scheduled Restormer run (option 2).

Fixes the two things that were leaving quality on the table in the repeated
4h warm-restarts:

  1. PROGRESSIVE PATCH SIZE (Restormer's actual recipe): start at 128px with a
     large batch and grow to 384px with batch 1, so the model gets a big
     receptive field by the end. Batch sizes are chosen to keep the per-step
     pixel budget ~constant (and within 16GB VRAM under AMP).

  2. PROPER LR SCHEDULE over the WHOLE run: linear warmup then a single cosine
     decay to ~0 across all TOTAL_STEPS -- instead of resetting cosine to 1e-4
     every restart (which never actually decayed, hence the plateau).

Also adds a FIXED validation set (cached once) so the eval PSNR/SSIM curve is
stable and actually comparable step-to-step, instead of the noisy 4-random-crop
eval that made "is this progress?" unanswerable.

Continues from the 2-channel noise-conditioned model. Writes to
restormer_progressive/.  Watch with the usual per-minute loop on
restormer_progressive.log.
"""

import math
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from train_restormer import (
    Restormer, FITSDeblurDataset, CharbonnierLoss, FFTLoss,
    compute_psnr, compute_ssim,
)


CFG = dict(
    resume='restormer_output/best_model_noisecond.pt',
    out_dir='restormer_progressive',
    total_steps=40000,
    warmup=800,
    lr_max=2e-4,
    lr_min=1e-6,
    weight_decay=1e-4,
    grad_clip=0.5,
    num_workers=4,
    eval_every=200,
    save_every=2000,
    max_hours=9.0,                 # wall-clock safety cap
    # progressive schedule: (until_step, patch, batch). Every phase's pixel
    # budget (patch^2 * batch) is kept <= 131072 -- the proven-safe 256x2 budget
    # (~14.8GB) -- so it fits in the 16GB card under AMP. 384 OOMs even at
    # batch 1, so the progression caps at 320 (still a bigger RF than 256).
    schedule=[
        (6000, 128, 8),    # 131072
        (14000, 160, 4),   # 102400
        (22000, 192, 3),   # 110592
        (31000, 256, 2),   # 131072
        (40000, 320, 1),   # 102400
    ],
    eval_size=256,
    eval_count=16,
)


def lr_at(step, c):
    if step < c['warmup']:
        return c['lr_max'] * step / max(1, c['warmup'])
    t = (step - c['warmup']) / max(1, c['total_steps'] - c['warmup'])
    t = min(max(t, 0.0), 1.0)
    return c['lr_min'] + 0.5 * (c['lr_max'] - c['lr_min']) * (1 + math.cos(math.pi * t))


def phase_for(step, schedule):
    for until, patch, batch in schedule:
        if step < until:
            return patch, batch
    return schedule[-1][1], schedule[-1][2]


def build_loader(patch, batch, c):
    ds = FITSDeblurDataset('data/sharp', 'data/blur', patch)
    return DataLoader(ds, batch_size=batch, shuffle=True, num_workers=c['num_workers'],
                      pin_memory=True, drop_last=True,
                      persistent_workers=c['num_workers'] > 0)


def make_fixed_eval(device, c):
    """Cache a fixed set of eval crops once -> stable, comparable metric."""
    ds = FITSDeblurDataset('data/sharp', 'data/blur', c['eval_size'], augment=False)
    blur, sharp = [], []
    for i in range(c['eval_count']):
        b, s = ds[i * (len(ds) // c['eval_count'])]
        blur.append(b); sharp.append(s)
    return torch.stack(blur).to(device), torch.stack(sharp).to(device)


def train():
    c = CFG
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Restormer().to(device)
    if c['resume'] and Path(c['resume']).exists():
        st = torch.load(c['resume'], map_location=device)
        sd = st['model'] if isinstance(st, dict) and 'model' in st else st
        model.load_state_dict(sd)
        print(f"Resumed from {c['resume']}")
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=c['lr_max'],
                            weight_decay=c['weight_decay'], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    charb, fft = CharbonnierLoss(), FFTLoss()

    out_dir = Path(c['out_dir']); out_dir.mkdir(exist_ok=True)

    eval_blur, eval_sharp = make_fixed_eval(device, c)

    print("=" * 70)
    print("Restormer PROGRESSIVE run (long schedule, fixed eval)")
    print("=" * 70)
    print(f"Device: {device} | Params: {n_params:,} | Total steps: {c['total_steps']}")
    print(f"LR: warmup {c['warmup']} -> cos {c['lr_max']}->{c['lr_min']} | "
          f"fixed-eval crops: {c['eval_count']}@{c['eval_size']}px")
    print(f"Schedule (until,patch,batch): {c['schedule']}")
    print(f"Started {datetime.now().strftime('%H:%M:%S')}")
    print("-" * 70)

    start = time.time()
    step = 0
    cur_patch, cur_batch = phase_for(0, c['schedule'])
    loader = build_loader(cur_patch, cur_batch, c)
    print(f">>> phase: patch={cur_patch} batch={cur_batch}")
    best_psnr, best_step = 0.0, 0
    losses, psnrs, ssims = [], [], []
    running = 0.0

    model.train()
    done = False
    while not done:
        for blur, sharp in loader:
            # switch progressive phase if needed
            p, b = phase_for(step, c['schedule'])
            if (p, b) != (cur_patch, cur_batch):
                cur_patch, cur_batch = p, b
                print(f">>> phase change @ step {step}: patch={p} batch={b}")
                loader = build_loader(cur_patch, cur_batch, c)
                break  # rebuild iterator

            blur, sharp = blur.to(device), sharp.to(device)
            for g in opt.param_groups:
                g['lr'] = lr_at(step, c)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(blur)
                loss = charb(pred, sharp) + 0.1 * fft(pred, sharp)

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), c['grad_clip'])
            scaler.step(opt)
            scaler.update()

            running += loss.item()
            step += 1

            if step % 50 == 0:
                avg = running / 50; running = 0.0; losses.append(avg)
                el = (time.time() - start) / 3600
                print(f"[{el:.2f}h] Step {step:6d}/{c['total_steps']} | p{cur_patch} | "
                      f"Loss: {loss.item():.5f} | Avg: {avg:.5f} | "
                      f"LR: {lr_at(step, c):.2e} | Best: {best_psnr:.1f}dB")

            if step % c['eval_every'] == 0:
                model.eval()
                with torch.no_grad():
                    # eval in small chunks: a single 16x256 forward is a ~1M-px
                    # inference spike that fragments the pool and OOMs the next
                    # training step. Chunks of 4 keep it within the train budget.
                    pe = torch.cat([model(eval_blur[i:i+4]).float()
                                    for i in range(0, eval_blur.shape[0], 4)])
                    p_ = float(np.mean([compute_psnr(pe[i:i+1], eval_sharp[i:i+1])
                                        for i in range(pe.shape[0])]))
                    s_ = float(np.mean([compute_ssim(pe[i:i+1], eval_sharp[i:i+1])
                                        for i in range(pe.shape[0])]))
                    psnrs.append(p_); ssims.append(s_)
                    if p_ > best_psnr:
                        best_psnr, best_step = p_, step
                        torch.save(model.state_dict(), out_dir / 'best_model.pt')
                    print(f"\n>>> Step {step} | FIXED-EVAL PSNR: {p_:.2f}dB | "
                          f"SSIM: {s_:.4f} | Best: {best_psnr:.2f}dB @ {best_step}\n")
                del pe
                torch.cuda.empty_cache()
                model.train()

            if step % c['save_every'] == 0:
                torch.save({'step': step, 'model': model.state_dict(),
                            'opt': opt.state_dict(), 'best': best_psnr},
                           out_dir / f'ckpt_{step}.pt')
                print(f">>> saved ckpt_{step}.pt")

            if step >= c['total_steps'] or (time.time() - start) / 3600 >= c['max_hours']:
                done = True
                break

    torch.save(model.state_dict(), out_dir / 'final_model.pt')
    print("\n" + "=" * 70)
    print(f"DONE. steps={step} time={(time.time()-start)/3600:.2f}h "
          f"Best fixed-eval PSNR: {best_psnr:.2f}dB @ {best_step}")
    print("=" * 70)
    try:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
        a1.plot(losses); a1.set_title('Loss'); a1.set_yscale('log')
        if psnrs:
            a2.plot([i * c['eval_every'] for i in range(len(psnrs))], psnrs, 'b-')
            a2.axhline(best_psnr, color='r', ls='--')
        a2.set_title(f'Fixed-eval PSNR (best {best_psnr:.2f}dB)')
        plt.tight_layout(); plt.savefig(out_dir / 'curves.png', dpi=130); plt.close()
    except Exception as e:
        print('curve plot skipped:', e)


if __name__ == '__main__':
    train()
