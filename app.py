"""14. Hafta Canlı Web Demo Arayüzü (Gradio + RGB Akıllı Ön İşleme + TTA).

Çalıştırma:
    python app.py
"""

from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
import gradio as gr

from src.model import FashionCNN
from src.preprocess import smart_preprocess

CLASS_NAMES_TR = [
    "Tişört/Üst", "Pantolon", "Kazak", "Elbise", "Kaban",
    "Sandalet", "Gömlek", "Spor Ayakkabı", "Çanta", "Bot"
]
NORM_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])

MODEL = FashionCNN()
CKPT = torch.load("outputs/best_cnn.pt", map_location="cpu", weights_only=False)
MODEL.load_state_dict(CKPT["state_dict"])
MODEL.eval()


def classify_product(image: Image.Image):
    if image is None:
        return {}, None
    processed_28 = smart_preprocess(image)
    x = NORM_TF(processed_28).unsqueeze(0)
    with torch.no_grad():
        p1 = F.softmax(MODEL(x), dim=1)
        p2 = F.softmax(MODEL(torch.flip(x, dims=[3])), dim=1)
        probs = (0.5 * (p1 + p2)).squeeze().numpy()
    scores = {CLASS_NAMES_TR[i]: float(probs[i]) for i in range(10)}
    preview = processed_28.resize((168, 168), Image.NEAREST)
    return scores, preview


example_paths = sorted(Path("demo_samples").glob("*.png"))
examples = [[str(p)] for p in example_paths]

demo = gr.Interface(
    fn=classify_product,
    inputs=gr.Image(type="pil", label="Ürün Görseli Yükleyin (Düz Zeminli Önerilir)"),
    outputs=[
        gr.Label(num_top_classes=3, label="En Olası 3 Ürün Kategorisi (TTA)"),
        gr.Image(type="pil", label="Modelin Gördüğü Ön İşlenmiş Görüntü (28×28)"),
    ],
    examples=examples,
    examples_per_page=len(examples),
    flagging_mode="never",
    title="E-Ticaret Otomatik Ürün Kategorilendirme — 3-Bloklu CNN Canlı Demo",
    description=(
        "Fashion-MNIST (70.000 ürün) üzerinde 12 epoch + RandomCrop + TTA ile eğitilmiş 140.458 parametreli "
        "3-bloklu CNN (%90,37 test doğruluğu). Gerçek RGB fotoğraflar otomatik arka plan ayrımı ile 28×28 silüete çevrilir."
    ),
)

if __name__ == "__main__":
    demo.launch(share=False)
