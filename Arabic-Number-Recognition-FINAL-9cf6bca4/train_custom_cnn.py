"""Train the custom CNN. Best checkpoint is chosen by VALIDATION accuracy. Test set is never touched here.

python train_custom_cnn.py --data data/processed/final_dataset.npz --epochs 20
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import CustomCNN
from transforms_custom import transform_custom_cnn
from data import DigitDataset, load_split


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def run_eval(model, loader, device, crit):
    model.eval()
    loss_sum = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/final_dataset.npz")
    p.add_argument("--out", default="models")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--smooth", type=float, default=0.05)
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--tag", default="custom_cnn")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    Xtr, ytr = load_split(a.data, "train")
    Xva, yva = load_split(a.data, "val")
    tr_ds = DigitDataset(Xtr, ytr, transform_custom_cnn(train=not a.no_aug))
    va_ds = DigitDataset(Xva, yva, transform_custom_cnn(train=False))
    tr = DataLoader(tr_ds, a.bs, shuffle=True, num_workers=2, drop_last=True)
    va = DataLoader(va_ds, 512, num_workers=2)

    model = CustomCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    crit = nn.CrossEntropyLoss(label_smoothing=a.smooth)
    val_crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, epochs=a.epochs, steps_per_epoch=len(tr))

    hist, best, t0 = [], 0.0, time.time()
    ckpt = os.path.join(a.out, f"{a.tag}_best.pt")
    for ep in range(1, a.epochs + 1):
        model.train()
        ls = cr = n = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step(); sched.step()
            ls += loss.item() * len(y); cr += (out.argmax(1) == y).sum().item(); n += len(y)
        vl, va_acc = run_eval(model, va, device, val_crit)
        row = dict(epoch=ep, train_loss=ls / n, train_acc=cr / n, val_loss=vl, val_acc=va_acc)
        hist.append(row)
        flag = ""
        if va_acc > best:
            best = va_acc
            torch.save({"model_state": model.state_dict(), "val_acc": va_acc, "epoch": ep,
                        "args": vars(a)}, ckpt)
            flag = " *saved*"
        print(f"ep {ep:02d} | train {row['train_loss']:.4f}/{row['train_acc']:.4f} "
              f"| val {vl:.4f}/{va_acc:.4f}{flag}")

    train_time = time.time() - t0
    summary = dict(best_val_acc=best, train_time_sec=round(train_time, 1), device=device,
                   n_params=n_params, model_size_mb=round(os.path.getsize(ckpt) / 1e6, 3),
                   args=vars(a), history=hist)
    with open(os.path.join(a.out, f"{a.tag}_log.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBest val acc {best:.4f} | time {train_time/60:.1f} min | "
          f"params {n_params:,} | checkpoint {summary['model_size_mb']} MB")

    # the assignment asks for the loss/accuracy curve: write it next to the log
    try:
        from plot_training_curves import plot
        plot(os.path.join(a.out, f"{a.tag}_log.json"),
             os.path.join("figures", f"training_curves_{a.tag}.png"),
             title=f"Custom CNN ({a.tag}) - training curves")
    except Exception as e:
        print(f"(could not draw the training curve: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
