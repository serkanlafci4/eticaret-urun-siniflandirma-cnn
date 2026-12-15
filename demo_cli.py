"""Eğitilmiş CNN modeliyle TTA destekli terminal canlı demo betiği."""

import sys
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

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


def predict_image(img_path: str, ckpt_path: str = "outputs/best_cnn.pt"):
    model = FashionCNN()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    img = Image.open(img_path)
    processed = smart_preprocess(img)
    x = NORM_TF(processed).unsqueeze(0)
    with torch.no_grad():
        p1 = F.softmax(model(x), dim=1)
        p2 = F.softmax(model(torch.flip(x, dims=[3])), dim=1)
        probs = (0.5 * (p1 + p2)).squeeze().numpy()
    top3 = probs.argsort()[::-1][:3]
    print(f"\nGörüntü: {Path(img_path).name}")
    for rank, idx in enumerate(top3, 1):
        print(f"  {rank}. {CLASS_NAMES_TR[idx]:<15} : %{probs[idx]*100:5.2f}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "demo_samples/09_Bot.png"
    predict_image(target)
