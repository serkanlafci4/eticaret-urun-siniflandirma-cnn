"""Sunumun demo slaytındaki görseli (outputs/demo_showcase.png) üretir.

demo_samples/ içinden dört örneği depodaki CNN ağırlıklarıyla (TTA: orijinal + yatay
çevrilmiş ortalaması) sınıflandırır ve gerçek tahminleri 2x2 bir ızgarada gösterir.

Kullanım (depo kökünden):
    python docs/demo_gorseli_olustur.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import FashionCNN  # noqa: E402
from src.preprocess import smart_preprocess  # noqa: E402

CLASS_NAMES_TR = ["Tişört/Üst", "Pantolon", "Kazak", "Elbise", "Kaban",
                  "Sandalet", "Gömlek", "Spor Ayakkabı", "Çanta", "Bot"]
SAMPLES = ["09_Bot.png", "08_Çanta.png", "02_Kazak.png", "06_Gömlek.png"]
TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


def load_model():
    model = FashionCNN()
    state = torch.load(ROOT / "outputs" / "best_cnn.pt", map_location="cpu")
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state)
    return model.eval()


def predict(model, img):
    """demo_cli.py ve app.py ile aynı yol: smart_preprocess → normalizasyon → TTA."""
    x = TRANSFORM(smart_preprocess(img)).unsqueeze(0)
    with torch.no_grad():
        p = 0.5 * (F.softmax(model(x), 1) + F.softmax(model(torch.flip(x, dims=[3])), 1))
    conf, idx = p.squeeze().max(0)
    return CLASS_NAMES_TR[int(idx)], float(conf)


def pct(v):
    return f"%{v * 100:.2f}".replace(".", ",")


def main():
    model = load_model()
    # Slayttaki çerçeveyle aynı oran (880x1019)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 10.19), dpi=200)
    fig.patch.set_facecolor("white")
    fig.suptitle("Eğitilmiş CNN ile gerçek test tahminleri (TTA)", fontsize=17, fontweight="bold", y=0.985)
    for ax, name in zip(axes.flat, SAMPLES):
        # Dosyalar baştaki sınıf numarasıyla eşlenir (macOS dosya adlarındaki Türkçe harfleri ayrıştırılmış saklar)
        path = next(p for p in sorted((ROOT / "demo_samples").glob("*.png")) if p.name[:2] == name[:2])
        img = Image.open(path)
        true_label = CLASS_NAMES_TR[int(path.stem[:2])]
        pred, conf = predict(model, img)
        color = "#0f766e" if pred == true_label else "#b91c1c"
        ax.imshow(img.convert("L"), cmap="gray", interpolation="nearest")
        ax.set_title(f"Tahmin: {pred} ({pct(conf)})\nGerçek: {true_label}",
                     fontsize=14, fontweight="bold", color=color, pad=8)
        ax.axis("off")
        print(f"{path.name}: {pred} {pct(conf)} (gerçek: {true_label})")
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.0)
    out = ROOT / "outputs" / "demo_showcase.png"
    fig.savefig(out, facecolor="white")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
