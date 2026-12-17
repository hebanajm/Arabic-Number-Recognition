"""Person 4 - train the ResNet18 transfer-learning model.

python transfer_train.py --data data/processed/final_dataset.npz --epochs 8
python transfer_train.py --smoke          # 2 batches + 256 val images, proves the scaffold runs
python transfer_train.py --smoke --bs 8 --workers 0     # if RAM is tight

ResNet18 at 224x224 needs a GPU for real training: Person 3's 698 s run used a CUDA device.
Train on the same Colab GPU type (T4) so the training-time comparison means something.

What it writes, so the comparison with Person 3 is apples to apples:
  models/transfer_resnet18_best.pt       PLAIN state_dict (torch.save(model.state_dict()))
  models/transfer_resnet18_log.json      history, train_time_sec, n_params, model_size_mb

Best checkpoint is chosen on VALIDATION accuracy only; the test set is never touched here.
Run this on the SAME machine as Person 3's run (698 s) - otherwise the training-time
comparison is meaningless.
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import DigitDataset, load_split
from transfer_model import build_transfer_resnet18
from transfer_transform import transform_transfer_learning

HERE = os.path.dirname(os.path.abspath(__file__))


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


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
    p.add_argument("--data", default=os.path.join(HERE, "..", "data", "processed", "final_dataset.npz"))
    p.add_argument("--out", default=os.path.join(HERE, "models"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--smooth", type=float, default=0.05)
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tag", default="transfer_resnet18")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true",
                   help="2 training batches + 256 validation images, to prove the scaffold runs")
    a = p.parse_args()

    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    data_path = a.data if os.path.exists(a.data) else os.path.join(HERE, "..", a.data)

    Xtr, ytr = load_split(data_path, "train")
    Xva, yva = load_split(data_path, "val")
    tr_ds = DigitDataset(Xtr, ytr, transform_transfer_learning(train=True))
    va_ds = DigitDataset(Xva, yva, transform_transfer_learning(train=False))
    if a.smoke:      # keep the smoke test cheap: 256 validation images, 2 training batches
        from torch.utils.data import Subset
        va_ds = Subset(va_ds, range(min(256, len(va_ds))))
    tr = DataLoader(tr_ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    va = DataLoader(va_ds, a.bs, num_workers=a.workers)

    pretrained = not a.no_pretrained
    try:
        model = build_transfer_resnet18(pretrained=pretrained,
                                        freeze_backbone=a.freeze_backbone).to(device)
    except Exception as e:                      # no internet for the ImageNet weights
        print(f"! could not load ImageNet weights ({type(e).__name__}: {e})")
        print("! continuing from random initialisation - tell the report if this happens")
        pretrained = False
        model = build_transfer_resnet18(pretrained=False,
                                        freeze_backbone=a.freeze_backbone).to(device)

    n_params = sum(q.numel() for q in model.parameters())
    n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
    crit = nn.CrossEntropyLoss(label_smoothing=a.smooth)
    val_crit = nn.CrossEntropyLoss()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, epochs=a.epochs, steps_per_epoch=len(tr))

    hist, best, t0 = [], 0.0, time.time()
    ckpt = os.path.join(a.out, f"{a.tag}_best.pt")
    for ep in range(1, a.epochs + 1):
        model.train()
        ls = cr = n = 0
        for bi, (x, y) in enumerate(tr):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step(); sched.step()
            ls += loss.item() * len(y); cr += (out.argmax(1) == y).sum().item(); n += len(y)
            if a.smoke and bi >= 1:
                break
        vl, va_acc = run_eval(model, va, device, val_crit)
        row = dict(epoch=ep, train_loss=ls / n, train_acc=cr / n, val_loss=vl, val_acc=va_acc)
        hist.append(row)
        flag = ""
        if va_acc > best:
            best = va_acc
            torch.save(model.state_dict(), ckpt)      # plain state_dict on purpose
            flag = " *saved*"
        print(f"ep {ep:02d} | train {row['train_loss']:.4f}/{row['train_acc']:.4f} "
              f"| val {vl:.4f}/{va_acc:.4f}{flag}")
        if a.smoke:
            break

    train_time = time.time() - t0
    summary = dict(model="transfer_resnet18", pretrained=pretrained,
                   freeze_backbone=a.freeze_backbone,
                   best_val_acc=best, train_time_sec=round(train_time, 1), device=device,
                   n_params=n_params, n_trainable_params=n_train,
                   model_size_mb=round(os.path.getsize(ckpt) / 1e6, 3),
                   smoke_test=bool(a.smoke), args=vars(a), history=hist)
    with open(os.path.join(a.out, f"{a.tag}_log.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBest val acc {best:.4f} | time {train_time/60:.1f} min | params {n_params:,} "
          f"| checkpoint {summary['model_size_mb']} MB")
    if a.smoke:
        print("SMOKE RUN: these numbers are not a result, delete the log before reporting.")


if __name__ == "__main__":
    main()
