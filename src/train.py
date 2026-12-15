"""E-Ticaret Ürün Sınıflandırma (Fashion-MNIST) — Tekrar Üretilebilir Eğitim Betiği.

İki aşamalı eğitim:
    1. Aşama: --epochs epoch, RandomHorizontalFlip, AdamW + CosineAnnealingLR (lr=--lr)
    2. Aşama (isteğe bağlı): --finetune_epochs epoch, Flip + RandomCrop(28, padding=--crop_pad),
       daha düşük öğrenme oranıyla (--finetune_lr) yeni bir kosinüs çizelgesi

Kullanım (depo kökünden):
    python src/train.py --arch mlp --epochs 8
    python src/train.py --arch cnn --epochs 8 --finetune_epochs 4
    python src/evaluate.py          # test metrikleri, grafikler, results_summary.json

Her epoch sonunda doğrulama başarımı en iyi olan ağırlık outputs/best_<arch>.pt dosyasına,
eğitim geçmişi outputs/history_<arch>.json dosyasına yazılır.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BaselineMLP, FashionCNN  # noqa: E402

MEAN, STD = (0.2860,), (0.3530,)
ARCH_NAMES = {"cnn": "FashionCNN_3Block", "mlp": "Baseline_MLP"}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Bir epoch çalıştırır; optimizer verilirse eğitir. (ortalama kayıp, doğruluk) döner."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="cnn", choices=["cnn", "mlp"])
    parser.add_argument("--epochs", type=int, default=8, help="1. aşama epoch sayısı")
    parser.add_argument("--finetune_epochs", type=int, default=0, help="2. aşama (RandomCrop) epoch sayısı")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--finetune_lr", type=float, default=5e-4)
    parser.add_argument("--crop_pad", type=int, default=2)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cihaz: {device} | Mimari: {args.arch} | Ayar: {vars(args)}")

    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    flip_tf = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5), *norm])
    crop_tf = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5),
                                  transforms.RandomCrop(28, padding=args.crop_pad), *norm])
    eval_tf = transforms.Compose(norm)

    train_flip = datasets.FashionMNIST(root=args.data_dir, train=True, download=True, transform=flip_tf)
    train_crop = datasets.FashionMNIST(root=args.data_dir, train=True, download=False, transform=crop_tf)
    train_eval = datasets.FashionMNIST(root=args.data_dir, train=True, download=False, transform=eval_tf)
    targets = np.asarray(train_eval.targets)
    tr_idx, va_idx = train_test_split(np.arange(len(targets)), test_size=0.10,
                                      stratify=targets, random_state=args.seed)
    print(f"Eğitim: {len(tr_idx)} | Doğrulama: {len(va_idx)} (stratified, seed={args.seed})")

    gen = torch.Generator().manual_seed(args.seed)
    va_loader = DataLoader(Subset(train_eval, va_idx), batch_size=512, shuffle=False)
    stages = [("flip", Subset(train_flip, tr_idx), args.epochs, args.lr)]
    if args.finetune_epochs > 0:
        stages.append(("flip+crop", Subset(train_crop, tr_idx), args.finetune_epochs, args.finetune_lr))

    model = (FashionCNN() if args.arch == "cnn" else BaselineMLP()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, ep_global, t0 = -1.0, 0, time.time()
    for stage_name, subset, n_ep, lr in stages:
        tr_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, generator=gen)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_ep, eta_min=1e-5)
        for _ in range(n_ep):
            ep_global += 1
            tr_loss, tr_acc = run_epoch(model, tr_loader, criterion, device, optimizer)
            scheduler.step()
            va_loss, va_acc = run_epoch(model, va_loader, criterion, device)
            for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
                history[k].append(round(v, 4))
            print(f"[{stage_name:9}] Epoch {ep_global:02d} | train loss {tr_loss:.4f} acc %{tr_acc * 100:.2f} | "
                  f"val loss {va_loss:.4f} acc %{va_acc * 100:.2f}")
            if va_acc > best_acc:
                best_acc = va_acc
                torch.save({"arch": ARCH_NAMES[args.arch], "state_dict": model.state_dict(), "val_acc": best_acc},
                           out_dir / f"best_{args.arch}.pt")

    train_seconds = round(time.time() - t0, 1)
    history["config"] = {**vars(args), "device": str(device), "params": n_params,
                         "train_seconds": train_seconds, "best_val_acc": round(best_acc, 4)}
    (out_dir / f"history_{args.arch}.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(f"Tamamlandı ({train_seconds} sn). En iyi doğrulama başarımı: %{best_acc * 100:.2f}")


if __name__ == "__main__":
    main()
