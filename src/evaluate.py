"""Eğitilmiş MLP ve CNN ağırlıklarını 10.000 test görüntüsünde değerlendirir.

Üretilen çıktılar (outputs/):
    results_summary.json   - metrikler, sınıf bazlı F1, eğitim geçmişi, en sık karışıklıklar
    confusion_matrix.png   - CNN 10x10 karmaşıklık matrisi
    training_curves.png    - kayıp / doğruluk eğrileri (history_*.json varsa)
    error_analysis.png     - en yüksek güvenle yanlış tahmin edilen 8 örnek

Kullanım (depo kökünden):
    python src/evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BaselineMLP, FashionCNN  # noqa: E402

MEAN, STD = (0.2860,), (0.3530,)
CLASS_NAMES_TR = [
    "Tişört/Üst", "Pantolon", "Kazak", "Elbise", "Kaban",
    "Sandalet", "Gömlek", "Spor Ayakkabı", "Çanta", "Bot",
]
SHORT = ["Tişört", "Pant.", "Kazak", "Elbise", "Kaban", "Sand.", "Gömlek", "Spor A.", "Çanta", "Bot"]
MODELS = {"mlp": (BaselineMLP, "Baseline_MLP"), "cnn": (FashionCNN, "FashionCNN_3Block")}


@torch.no_grad()
def predict_probs(model, loader, tta: bool):
    probs = []
    for x, _ in loader:
        p = F.softmax(model(x), dim=1)
        if tta:
            p = 0.5 * (p + F.softmax(model(torch.flip(x, dims=[3])), dim=1))
        probs.append(p)
    return torch.cat(probs).numpy()


def metrics(y, pred):
    per_f1 = f1_score(y, pred, average=None)
    return {
        "test_accuracy": round(accuracy_score(y, pred), 4),
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "macro_precision": round(precision_score(y, pred, average="macro"), 4),
        "macro_recall": round(recall_score(y, pred, average="macro"), 4),
        "per_class_f1": {CLASS_NAMES_TR[i]: round(float(v), 4) for i, v in enumerate(per_f1)},
    }


def plot_curves(summary, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = {"cnn": ("#14284b", "#0f766e"), "mlp": ("#b45309", "#b45309")}
    for arch in ("cnn", "mlp"):
        h = summary[arch].get("history")
        if not h:
            continue
        ep = range(1, len(h["train_loss"]) + 1)
        c_tr, c_va = styles[arch]
        name = arch.upper()
        a1.plot(ep, h["train_loss"], "-o", color=c_tr, ms=4, label=f"{name} Eğitim", alpha=1 if arch == "cnn" else 0.5)
        a1.plot(ep, h["val_loss"], "--o", color=c_va, ms=4, label=f"{name} Doğrulama")
        a2.plot(ep, [v * 100 for v in h["train_acc"]], "-o", color=c_tr, ms=4, label=f"{name} Eğitim", alpha=1 if arch == "cnn" else 0.5)
        a2.plot(ep, [v * 100 for v in h["val_acc"]], "--o", color=c_va, ms=4, label=f"{name} Doğrulama")
    a1.set(title="Kayıp (Loss) Eğrisi", xlabel="Epoch", ylabel="Cross-Entropy Kaybı")
    a2.set(title="Doğruluk (Accuracy) Eğrisi", xlabel="Epoch", ylabel="Doğruluk (%)")
    for a in (a1, a2):
        a.grid(alpha=0.3, ls="--")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm, acc, path):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=SHORT, yticklabels=SHORT, ax=ax)
    ax.set(xlabel="Tahmin Edilen Sınıf", ylabel="Gerçek Sınıf",
           title=f"3-Bloklu CNN Karmaşıklık Matrisi (Test N = {cm.sum():,}, Doğruluk = %{acc * 100:.2f})".replace(",", "."))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_errors(raw_images, y, probs, path, n=8):
    pred = probs.argmax(1)
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    fig, axes = plt.subplots(2, n // 2, figsize=(10, 5.4))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(raw_images[i], cmap="gray")
        ax.set_title(f"Gerçek: {CLASS_NAMES_TR[y[i]]}\nTahmin: {CLASS_NAMES_TR[pred[i]]} (%{probs[i, pred[i]] * 100:.1f})",
                     fontsize=8.5, color="#b91c1c")
        ax.axis("off")
    fig.suptitle("En Yüksek Güvenle Yanlış Sınıflandırılan Test Örnekleri (CNN + TTA)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--no_tta", action="store_true", help="CNN için TTA (yatay çevirme ortalaması) kapat")
    args = parser.parse_args()
    out = Path(args.output_dir)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    test_ds = datasets.FashionMNIST(root=args.data_dir, train=False, download=True, transform=tf)
    loader = DataLoader(test_ds, batch_size=1000, shuffle=False)
    y = test_ds.targets.numpy()

    summary = {
        "dataset": {"name": "Fashion-MNIST (Xiao et al., 2017)", "total": 70000, "train": 54000,
                    "val": 6000, "test": len(test_ds), "classes": CLASS_NAMES_TR},
    }
    cnn_probs = None
    for arch, (cls, name) in MODELS.items():
        ckpt = torch.load(out / f"best_{arch}.pt", map_location="cpu", weights_only=False)
        model = cls()
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        tta = arch == "cnn" and not args.no_tta
        probs = predict_probs(model, loader, tta)
        entry = {"model": name, "params": sum(p.numel() for p in model.parameters()),
                 "tta": tta, "best_val_acc": round(float(ckpt.get("val_acc", float("nan"))), 4)}
        entry.update(metrics(y, probs.argmax(1)))
        hist_file = out / f"history_{arch}.json"
        if hist_file.exists():
            hist = json.loads(hist_file.read_text(encoding="utf-8"))
            entry["epochs"] = len(hist["train_loss"])
            entry["train_config"] = hist.get("config")
            entry["history"] = {k: hist[k] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
        summary[arch] = entry
        if arch == "cnn":
            cnn_probs = probs
        print(f"{name:<18} params={entry['params']:,}  TTA={tta}  "
              f"test_acc=%{entry['test_accuracy'] * 100:.2f}  macro_f1=%{entry['macro_f1'] * 100:.2f}  "
              f"precision=%{entry['macro_precision'] * 100:.2f}")

    pred = cnn_probs.argmax(1)
    cm = confusion_matrix(y, pred)
    off = [(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j]
    off.sort(reverse=True)
    total_err = int((pred != y).sum())
    shirt = CLASS_NAMES_TR.index("Gömlek")
    summary["cnn_total_errors"] = total_err
    summary["cnn_errors_true_shirt"] = int(cm[shirt].sum() - cm[shirt, shirt])
    summary["cnn_errors_involving_shirt"] = int(cm[shirt].sum() + cm[:, shirt].sum() - 2 * cm[shirt, shirt])
    summary["top_confusions"] = [{"true": CLASS_NAMES_TR[i], "pred": CLASS_NAMES_TR[j], "count": c} for c, i, j in off[:5]]
    summary["confusion_matrix"] = cm.tolist()

    (out / "results_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_confusion(cm, summary["cnn"]["test_accuracy"], out / "confusion_matrix.png")
    plot_errors(test_ds.data.numpy(), y, cnn_probs, out / "error_analysis.png")
    if any("history" in summary[a] for a in MODELS):
        plot_curves(summary, out / "training_curves.png")

    print(f"CNN toplam hata: {total_err}  | Gerçek sınıfı Gömlek olan hata: {summary['cnn_errors_true_shirt']}"
          f"  | Gömlek'in dahil olduğu hata: {summary['cnn_errors_involving_shirt']}")
    print("En sık karışıklıklar:", ", ".join(f"{d['true']}→{d['pred']} ({d['count']})" for d in summary["top_confusions"]))
    print(f"Kaydedildi: {out / 'results_summary.json'}")


if __name__ == "__main__":
    main()
