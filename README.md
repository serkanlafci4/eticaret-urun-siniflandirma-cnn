# E-Ticaret Otomatik Ürün Kategorilendirme — 3-Bloklu CNN vs. MLP

Derin Öğrenme Dersi Dönem Projesi. **Fashion-MNIST** (70.000 Zalando ürün görüntüsü, 28×28 gri tonlamalı, 10 dengeli kategori) üzerinde uçtan uca bir görüntü sınıflandırma uygulaması: veri hazırlığı → eğitim → değerlendirme → canlı demo.

## Ekip

| Üye | Öğrenci No | Görev |
| --- | --- | --- |
| Mustafa Samet Araz | 23120205013 | Veri Hazırlığı ve Model Eğitimi |
| Serkan Lafçı | 23120205044 | Analiz, Demo ve Rapor |

## Sonuçlar (10.000 test görüntüsü)

| Model | Parametre | Epoch | En İyi Doğrulama | Test Doğruluğu | Macro F1 | Macro Kesinlik |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3-Katmanlı MLP (Baseline) | 235.914 | 8 | %89,68 | %88,51 | %88,47 | %88,48 |
| **3-Bloklu CNN (+TTA)** | **140.458** | **8 + 4** | **%91,63** | **%90,37** | **%90,37** | **%90,43** |

CNN, MLP'ye göre **%40,5 daha az parametreyle** test doğruluğunda **+1,86 puan**, Macro F1'de **+1,90 puan** daha iyi. 10.000 test görüntüsünde toplam 963 hata var. En zor sınıf Gömlek (F1 %71,5): Tişört/Üst ve Kaban ile karışıyor.

Tüm sayılar `outputs/results_summary.json` dosyasından alınmıştır ve `python src/evaluate.py` ile yeniden üretilebilir.

| Eğitim eğrileri | Karmaşıklık matrisi |
| --- | --- |
| ![](outputs/training_curves.png) | ![](outputs/confusion_matrix.png) |

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Canlı demo (eğitilmiş ağırlıklar depoda hazır)

```bash
python demo_cli.py demo_samples/09_Bot.png   # terminal: en olası 3 sınıf
python app.py                                # Gradio web arayüzü → http://127.0.0.1:7860
```

Web arayüzü gerçek RGB ürün fotoğraflarını da kabul eder. `src/preprocess.py` arka planı ayırır ve ürünü 28×28 siyah zeminli silüete çevirir. Tahmin, test-time augmentation (orijinal ve yatay çevrilmiş görüntünün olasılık ortalaması) ile yapılır.

## Eğitimi yeniden üretme

```bash
python src/train.py --arch mlp --epochs 8                      # ~25 sn (Apple M serisi, MPS)
python src/train.py --arch cnn --epochs 8 --finetune_epochs 4  # ~3 dk (MPS)
python src/evaluate.py                                         # metrikler + grafikler → outputs/
python docs/rapor_olustur.py                                   # teknik rapor → docs/TeknikRapor.pdf
python docs/demo_gorseli_olustur.py                            # sunumdaki demo görseli → outputs/demo_showcase.png
python docs/egitim_grafigi_olustur.py                          # sunumdaki eğitim grafiği → outputs/training_curves_sunum.png
```

- **Veri ayrımı:** 60.000 eğitim görüntüsü `seed=42` ile katmanlı olarak 54.000 eğitim (%90) ve 6.000 doğrulama (%10) olarak bölünür. 10.000 test görüntüsü yalnızca `evaluate.py` içinde kullanılır.
- **Ortak ayarlar:** AdamW (lr=1,5e-3, weight_decay=1e-4), CosineAnnealingLR, CrossEntropyLoss(label_smoothing=0,05), batch=256, RandomHorizontalFlip.
- **CNN 2. aşama:** 4 epoch ince ayar. RandomCrop(28, padding=2) eklenir, lr=5e-4 ile yeni bir kosinüs çizelgesi başlar.
- En iyi doğrulama epoch'u `outputs/best_<arch>.pt` olarak kaydedilir. Eğitim geçmişi `outputs/history_<arch>.json` dosyasına yazılır.

Bu betiklerle Apple MPS üzerinde yapılan yeniden eğitimde CNN için %90,08, MLP için %88,26 test doğruluğu elde edildi. GPU hesaplamaları tam deterministik olmadığından sonuçlar ±0,3 puan değişebilir. Raporlanan sayılar depodaki ağırlıklara aittir.

## Klasör yapısı

```
├── src/
│   ├── model.py        # BaselineMLP ve FashionCNN mimarileri
│   ├── train.py        # iki aşamalı eğitim
│   ├── evaluate.py     # test metrikleri, karmaşıklık matrisi, hata analizi, grafikler
│   └── preprocess.py   # gerçek fotoğraf → 28×28 silüet
├── app.py              # Gradio web demo
├── demo_cli.py         # terminal demo
├── demo_samples/       # her sınıftan 1 test görseli
├── outputs/            # ağırlıklar (.pt), eğitim geçmişi, sonuçlar, grafikler
├── notebooks/          # Colab/Jupyter üzerinden çalıştırma
└── docs/               # teknik rapor (PDF + HTML + üretici betik) ve sunum
```

## Kaynaklar

1. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.
2. *State-of-the-Art Results with the Fashion-MNIST Dataset* (2024). Mathematics, 12(20), 3174.
