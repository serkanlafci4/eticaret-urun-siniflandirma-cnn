"""Gerçek RGB ürün fotoğrafları ve Fashion-MNIST için gelişmiş ön işleme modülü.

Açık veya renkli zeminli gerçek e-ticaret fotoğraflarında yalnızca gri ters çevirme
yerine kenar piksellerinden tahmin edilen arka plan rengine olan RGB Öklid uzaklığı
kullanılır; böylece beyaz/açık renkli tişörtler ve baskılı giysiler kaybolmadan
28x28 siyah zeminli silüete dönüştürülür.
"""

import numpy as np
from PIL import Image


def smart_preprocess(pil_img: Image.Image) -> Image.Image:
    gray = pil_img.convert("L")
    g_arr = np.array(gray, dtype=np.float32)
    g_border = np.concatenate([g_arr[0, :], g_arr[-1, :], g_arr[:, 0], g_arr[:, -1]])

    # 1. Zaten siyah zeminli Fashion-MNIST görseliyse orijinal hizalamayı koru
    if g_border.mean() <= 55.0:
        return gray.resize((28, 28), Image.LANCZOS)

    # 2. Gerçek RGB fotoğrafta arka plan rengini kenar medyanından tahmin et
    rgb = np.array(pil_img.convert("RGB"), dtype=np.float32)
    b_pixels = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    bg_rgb = np.median(b_pixels, axis=0)

    # Arka plan rengine RGB uzaklığı + parlaklık farkı
    color_dist = np.linalg.norm(rgb - bg_rgb, axis=2)
    if g_border.mean() > 127.0:
        lum_inv = np.clip(float(np.median(g_border)) - g_arr, 0.0, 255.0)
        salience = np.maximum(color_dist * 0.75, lum_inv)
    else:
        salience = color_dist

    # Arka plan gürültü tabanını temizle ve gama ile silüeti dolgunlaştır
    s_border = np.concatenate([salience[0, :], salience[-1, :], salience[:, 0], salience[:, -1]])
    floor = float(np.percentile(s_border, 80)) + 6.0
    arr = np.clip(salience - floor, 0.0, None)
    if arr.max() > 8.0:
        arr = (arr / arr.max()) ** 0.85 * 255.0

    # Ürünü sıkıca kırpıp oranını bozmadan 28x28 kanvasa (26x26 doluluk) ortala
    mask = arr > 18.0
    if mask.any():
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = Image.fromarray(arr[y0:y1, x0:x1].astype(np.uint8))
        crop.thumbnail((26, 26), Image.LANCZOS)
        canvas = Image.new("L", (28, 28), 0)
        offset = ((28 - crop.width) // 2, (28 - crop.height) // 2)
        canvas.paste(crop, offset)
        return canvas

    return Image.fromarray(arr.astype(np.uint8)).resize((28, 28), Image.LANCZOS)
