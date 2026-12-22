"""Sunumun sonuç slaytındaki eğitim grafiğini (outputs/training_curves_sunum.png) üretir.

Veriler outputs/results_summary.json içindeki eğitim geçmişinden okunur. Kayıp ve doğruluk
eğrileri slayttaki dikey çerçeveyi dolduracak şekilde alt alta çizilir.

Kullanım (depo kökünden):
    python docs/egitim_grafigi_olustur.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BG = "#f1f5f9"          # slayt arka planı
NAVY, TEAL, ORANGE, GRID = "#0f172a", "#0f766e", "#c2410c", "#cbd5e1"


def tr_num(v, decimals):
    return f"{v:.{decimals}f}".replace(".", ",")


def main():
    summary = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    cnn, mlp = summary["cnn"]["history"], summary["mlp"]["history"]
    ep_cnn = range(1, len(cnn["train_loss"]) + 1)
    ep_mlp = range(1, len(mlp["train_loss"]) + 1)
    stage1 = len(mlp["train_loss"])  # CNN'in 1. aşaması da 8 epoch

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#475569", "axes.labelcolor": NAVY,
                         "xtick.color": NAVY, "ytick.color": NAVY})
    # Slayttaki çerçeveyle aynı oran (3657600 x 4233672 EMU = 4,0 x 4,63 inç)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.0, 4.63), dpi=300, sharex=True)
    fig.patch.set_facecolor(BG)

    series = [
        (ax1, "train_loss", "val_loss", "Kayıp (cross-entropy)", 2),
        (ax2, "train_acc", "val_acc", "Doğruluk", 0),
    ]
    for ax, tr_key, val_key, ylabel, dec in series:
        scale = 100 if "acc" in tr_key else 1
        ax.set_facecolor(BG)
        ax.axvspan(stage1 + 0.5, len(cnn[tr_key]) + 0.5, color="#e2e8f0", zorder=0)
        ax.plot(ep_cnn, [v * scale for v in cnn[tr_key]], "-o", color=NAVY, lw=1.8, ms=3.5, label="CNN eğitim")
        ax.plot(ep_cnn, [v * scale for v in cnn[val_key]], "--o", color=TEAL, lw=1.8, ms=3.5, label="CNN doğrulama")
        ax.plot(ep_mlp, [v * scale for v in mlp[val_key]], ":s", color=ORANGE, lw=1.8, ms=3.5, label="MLP doğrulama")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.6, ls="--")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if scale == 100:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"%{v:.0f}"))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, d=dec: tr_num(v, 1)))

    ax1.text(stage1 + 0.7, ax1.get_ylim()[1], "RandomCrop\nince ayar", va="top", ha="left",
             fontsize=8, color="#475569")
    ax1.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    best = max(cnn["val_acc"]) * 100
    ax2.set_ylim(top=best + 3.2)
    ax2.text(len(cnn["val_acc"]) + 0.2, best + 1.0, f"En iyi: %{tr_num(best, 2)}", ha="right", va="bottom",
             fontsize=8.5, color=TEAL, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlim(0.5, len(cnn["train_loss"]) + 0.5)

    fig.tight_layout(h_pad=1.2)
    out = ROOT / "outputs" / "training_curves_sunum.png"
    fig.savefig(out, facecolor=BG)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
