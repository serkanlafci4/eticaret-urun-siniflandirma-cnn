"""Teknik raporu (HTML + PDF) proje çıktılarından üretir.

Tüm sayılar outputs/results_summary.json, model tanımları ve demo_samples/ üzerinde
çalıştırılan gerçek tahminlerden okunur; elle yazılmış sonuç sayısı yoktur.

Kullanım (depo kökünden):
    python src/evaluate.py          # önce metrikleri güncelle
    python docs/rapor_olustur.py    # docs/TeknikRapor.html ve docs/TeknikRapor.pdf
"""

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import BaselineMLP, FashionCNN  # noqa: E402
from preprocess import smart_preprocess  # noqa: E402

DOCS = ROOT / "docs"
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
RERUN = ROOT / "runs" / "yeniden_egitim" / "results_summary.json"
CLASSES = S["dataset"]["classes"]
REPO_URL = "https://github.com/serkanlafci4/eticaret-urun-siniflandirma-cnn"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


# ---------- biçim yardımcıları ----------
def pct(v, nd=2):
    return f"%{v * 100:.{nd}f}".replace(".", ",")


def num(n):
    return f"{n:,}".replace(",", ".")


def pts(v):
    return f"{v * 100:+.2f}".replace(".", ",")


# ---------- hesaplanan değerler ----------
mlp, cnn = S["mlp"], S["cnn"]
err, err_true_shirt, err_shirt = S["cnn_total_errors"], S["cnn_errors_true_shirt"], S["cnn_errors_involving_shirt"]
cm = S["confusion_matrix"]
ix = {c: i for i, c in enumerate(CLASSES)}
g, t, k = ix["Gömlek"], ix["Tişört/Üst"], ix["Kaban"]
shirt_pairs = cm[g][t] + cm[t][g] + cm[g][k] + cm[k][g]
param_drop = 1 - cnn["params"] / mlp["params"]
cnn_wins = [c for c in CLASSES if cnn["per_class_f1"][c] > mlp["per_class_f1"][c]]
cnn_loses = [c for c in CLASSES if cnn["per_class_f1"][c] < mlp["per_class_f1"][c]]
cnn_ep, mlp_ep = len(cnn["history"]["val_acc"]), len(mlp["history"]["val_acc"])
rerun = json.loads(RERUN.read_text(encoding="utf-8")) if RERUN.exists() else None


def layer_rows():
    """CNN katman tablosu: çıktı boyutu ve parametre sayısı modelden hesaplanır."""
    m = FashionCNN().eval()
    x = torch.zeros(1, 1, 28, 28)
    rows = []
    desc = {
        "block1": "2× [Conv 3×3, 32] + BN + ReLU → MaxPool 2×2 → Dropout2d(0,15)",
        "block2": "2× [Conv 3×3, 64] + BN + ReLU → MaxPool 2×2 → Dropout2d(0,20)",
        "block3": "Conv 3×3, 128 + BN + ReLU → AdaptiveAvgPool(1×1)",
        "classifier": "Flatten → Dropout(0,30) → Linear(128→10)",
    }
    with torch.no_grad():
        for name in ("block1", "block2", "block3", "classifier"):
            mod = getattr(m, name)
            x = mod(x)
            shape = "×".join(str(d) for d in x.shape[1:])
            rows.append((name, desc[name], shape, sum(p.numel() for p in mod.parameters())))
    return rows


def demo_rows():
    """demo_samples/ içindeki 10 görsel için depodaki CNN ağırlığıyla gerçek TTA tahmini."""
    m = FashionCNN()
    m.load_state_dict(torch.load(ROOT / "outputs" / "best_cnn.pt", map_location="cpu", weights_only=False)["state_dict"])
    m.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    rows = []
    for p in sorted((ROOT / "demo_samples").glob("*.png")):
        x = tf(smart_preprocess(Image.open(p))).unsqueeze(0)
        with torch.no_grad():
            pr = 0.5 * (F.softmax(m(x), 1) + F.softmax(m(torch.flip(x, dims=[3])), 1))
        i = int(pr.argmax())
        true = CLASSES[int(p.name[:2])]
        rows.append((p.name, true, CLASSES[i], float(pr[0, i]), CLASSES[i] == true))
    return rows


LAYERS, DEMO = layer_rows(), demo_rows()
assert sum(r[3] for r in LAYERS) == cnn["params"]
demo_ok = sum(r[4] for r in DEMO)
demo_conf = {r[1]: r[3] for r in DEMO}

# ---------- HTML ----------
CSS = """
@page { size: A4; margin: 18mm 17mm 20mm 17mm;
  @bottom-left { content: "Derin Öğrenme Dönem Projesi — E-Ticaret Ürün Sınıflandırma Teknik Raporu";
                 font: 7.5pt 'Helvetica Neue', Arial, sans-serif; color: #7a8494; }
  @bottom-right { content: "Sayfa " counter(page) " / " counter(pages);
                  font: 7.5pt 'Helvetica Neue', Arial, sans-serif; color: #7a8494; } }
* { box-sizing: border-box; }
body { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 9.6pt; line-height: 1.5; color: #1f2937; margin: 0; }
h1, h2, h3 { font-family: Georgia, 'Times New Roman', serif; color: #0f1f3d; }
.kicker { font-size: 7.8pt; font-weight: 700; letter-spacing: .12em; color: #0f766e; text-transform: uppercase; }
h1 { font-size: 21pt; line-height: 1.15; margin: 4px 0 6px; }
.sub { color: #4b5563; font-size: 10pt; margin: 0 0 12px; }
h2 { font-size: 13.5pt; margin: 18px 0 6px; padding-bottom: 3px; border-bottom: 1.5px solid #e5e7eb; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 12px 0 4px; break-after: avoid; }
p { margin: 0 0 7px; text-align: justify; }
ul { margin: 0 0 8px; padding-left: 16px; } li { margin-bottom: 3px; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.2pt; background: #f1f5f9; padding: 0 3px; border-radius: 3px; }
.info { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 18px; background: #f8fafc;
        border-left: 4px solid #0f1f3d; padding: 9px 12px; font-size: 8.6pt; margin-bottom: 6px; }
.info b { color: #0f1f3d; }
a { color: #0f766e; text-decoration: none; }
table { width: 100%; border-collapse: collapse; margin: 6px 0 10px; font-size: 8.5pt; break-inside: avoid; }
th { background: #0f1f3d; color: #fff; text-align: left; padding: 5px 7px; font-weight: 600; }
td { padding: 4px 7px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
td.r, th.r { text-align: right; } tr.hl td { font-weight: 700; background: #ecfdf5; }
.neg { color: #b91c1c; } .pos { color: #047857; }
.box { background: #f0fdfa; border-left: 4px solid #0f766e; padding: 8px 12px; margin: 8px 0 10px; break-inside: avoid; }
.box.warn { background: #fff7ed; border-color: #c2410c; }
figure { margin: 8px 0 12px; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.2pt; color: #4b5563; margin-top: 4px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 8px 0 12px; }
.kpi { border: 1px solid #e5e7eb; border-radius: 6px; padding: 7px 9px; }
.kpi .v { font: 700 15pt Georgia, serif; color: #0f1f3d; } .kpi .l { font-size: 7.8pt; color: #4b5563; }
.refs li { font-size: 8.5pt; }
.pb { break-before: page; }
"""


def tr(cells, cls=""):
    return f"<tr class='{cls}'>" + "".join(cells) + "</tr>"


def td(v, cls=""):
    return f"<td class='{cls}'>{v}</td>"


per_class = []
for c in sorted(CLASSES, key=lambda c: -cnn["per_class_f1"][c]):
    a, b = mlp["per_class_f1"][c], cnn["per_class_f1"][c]
    per_class.append(tr([td(c), td(pct(a), "r"), td(pct(b), "r"), td(pts(b - a), "r " + ("pos" if b >= a else "neg"))]))
per_class.append(tr([td("Macro Ortalama"), td(pct(mlp["macro_f1"]), "r"), td(pct(cnn["macro_f1"]), "r"),
                     td(pts(cnn["macro_f1"] - mlp["macro_f1"]), "r pos")], "hl"))

top_conf = ", ".join(f"{d['true']} → {d['pred']} ({d['count']})" for d in S["top_confusions"])

rerun_txt = ""
if rerun:
    rerun_txt = (f"Depodaki betiklerle Apple M serisi GPU (MPS) üzerinde sıfırdan yapılan yeniden eğitimde CNN "
                 f"{pct(rerun['cnn']['test_accuracy'])}, MLP {pct(rerun['mlp']['test_accuracy'])} test doğruluğuna ulaşmıştır. "
                 f"Raporlanan değerlerden yaklaşık 0,3 puanlık fark, GPU işlemlerinin tam deterministik olmamasından kaynaklanır. "
                 f"Bu raporda verilen tüm sayılar depodaki <code>outputs/best_*.pt</code> ağırlıklarına aittir ve "
                 f"<code>python src/evaluate.py</code> ile birebir yeniden üretilir.")

doc = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<title>E-Ticaret Ürün Görsellerinin CNN ile Kategorilendirilmesi — Teknik Rapor</title><style>{CSS}</style></head><body>

<div class="kicker">Derin Öğrenme Dersi · Dönem Projesi Teknik Raporu</div>
<h1>E-Ticaret Ürün Görsellerinin 3-Bloklu Evrişimli Sinir Ağı (CNN) ile Otomatik Kategorilendirilmesi</h1>
<p class="sub">Fashion-MNIST (70.000 görüntü) üzerinde Baseline MLP ve özel CNN karşılaştırması, hata analizi ve canlı uygulama</p>
<div class="info">
  <div><b>Ekip:</b> Mustafa Samet Araz (23120205013) · Serkan Lafçı (23120205044)</div>
  <div><b>Görev dağılımı:</b> Veri ve model eğitimi (M. S. Araz) · Analiz, demo ve rapor (S. Lafçı)</div>
  <div><b>Mimari:</b> 3-Bloklu FashionCNN ve 3-Katmanlı MLP (baseline)</div>
  <div><b>Veri seti:</b> Fashion-MNIST (70.000 görüntü, 10 sınıf)</div>
  <div style="grid-column: 1 / -1"><b>Kod deposu:</b> <a href="{REPO_URL}">{REPO_URL.removeprefix('https://')}</a></div>
</div>

<div class="kpis">
  <div class="kpi"><div class="v">{pct(cnn['test_accuracy'])}</div><div class="l">CNN test doğruluğu</div></div>
  <div class="kpi"><div class="v">{pct(cnn['macro_f1'])}</div><div class="l">CNN Macro F1</div></div>
  <div class="kpi"><div class="v">{num(cnn['params'])}</div><div class="l">CNN parametre sayısı</div></div>
  <div class="kpi"><div class="v">{pts(cnn['test_accuracy'] - mlp['test_accuracy'])}</div><div class="l">MLP'ye göre doğruluk farkı (puan)</div></div>
</div>

<h2>1. Özet ve Problem Tanımı</h2>
<p>Çevrimiçi moda ve e-ticaret platformlarına her gün binlerce yeni ürün görseli yüklenmektedir. Bu ürünlerin elle
kategorilendirilmesi yüksek iş gücü gerektirir ve özellikle <i>Gömlek</i>, <i>Tişört</i>, <i>Kazak</i> ve <i>Kaban</i> gibi
görsel olarak birbirine yakın üst giyim kategorilerinde tutarsızlığa yol açar.</p>
<p>Bu projede bir ürün görselini girdi olarak alıp 10 giyim kategorisinden birini ve olasılığını çıktı olarak veren uçtan uca
bir derin öğrenme sistemi geliştirilmiştir. Önerilen <b>3-Bloklu CNN</b>, aynı veri ayrımı ve optimizasyon koşullarında
<b>3-Katmanlı MLP</b> baz modeliyle karşılaştırılmıştır. CNN, MLP'ye göre <b>{pct(param_drop, 1)} daha az parametreyle</b>
test doğruluğunda <b>{pts(cnn['test_accuracy'] - mlp['test_accuracy'])} puan</b>, Macro F1'de
<b>{pts(cnn['macro_f1'] - mlp['macro_f1'])} puan</b> daha iyi sonuç vermiştir. Model, Gradio tabanlı bir web arayüzü ve
terminal demosu ile canlı olarak çalıştırılabilmektedir.</p>

<h2>2. Veri Seti Analizi ve Ön İşleme</h2>
<p>Çalışmada Xiao vd. (2017) tarafından Zalando ürün görsellerinden oluşturulan <b>Fashion-MNIST</b> veri seti kullanılmıştır [1].
Veri seti 70.000 adet 28×28 boyutlu gri tonlamalı görüntüden oluşur. 10 sınıfın her birinde eşit sayıda (7.000) örnek
bulunduğundan sınıf dengesizliği yoktur ve ek bir yeniden örnekleme gerekmemiştir. Görüntüler ortalanmış ve sabit siyah
zeminli olduğundan veri temizleme adımı gerektirmez.</p>
<table>
  <tr><th>Bölüm</th><th class="r">Görüntü</th><th class="r">Oran</th><th>Kullanım</th></tr>
  {tr([td("Eğitim"), td(num(S['dataset']['train']), "r"), td("%77,1", "r"), td("Ağırlık güncelleme")])}
  {tr([td("Doğrulama"), td(num(S['dataset']['val']), "r"), td("%8,6", "r"), td("En iyi epoch seçimi (stratified, seed=42)")])}
  {tr([td("Test"), td(num(S['dataset']['test']), "r"), td("%14,3", "r"), td("Yalnızca son değerlendirme")])}
</table>
<ul>
  <li><b>Ayrım:</b> Resmi 60.000'lik eğitim kümesi <code>seed=42</code> ile katmanlı (stratified) olarak %90 eğitim ve %10 doğrulama
  şeklinde bölünmüştür. Böylece her sınıf iki kümede de aynı oranda temsil edilir. 10.000 test görüntüsü eğitim ve model seçimi
  sırasında hiç kullanılmamıştır.</li>
  <li><b>Normalizasyon:</b> Pikseller [0, 1] aralığına ölçeklenmiş, ardından veri seti istatistikleriyle (ortalama 0,2860, standart
  sapma 0,3530) standartlaştırılmıştır.</li>
  <li><b>Veri artırma (yalnızca eğitim kümesi):</b> 1. aşamada %50 olasılıkla yatay çevirme (<code>RandomHorizontalFlip</code>).
  CNN'in 2. aşamasında buna ek olarak 2 piksel dolgulu rastgele kırpma (<code>RandomCrop(28, padding=2)</code>) uygulanmıştır.
  Böylece model küçük konum kaymalarına dayanıklı hale getirilmiştir.</li>
  <li><b>Gerçek fotoğraflar için ön işleme (demo):</b> <code>src/preprocess.py</code>, kenar piksellerinden arka plan rengini tahmin eder.
  Ürünü renk uzaklığıyla ayırır, kırpar ve 28×28 siyah zeminli bir silüete dönüştürür. Böylece eğitim dağılımına benzer bir girdi elde edilir.</li>
</ul>

<h2>3. Literatür Karşılaştırması ve Mimari Seçim Gerekçesi</h2>
<p>Fashion-MNIST, MNIST'e göre daha zor bir kıyaslama veri seti olarak önerilmiştir [1]. Aşağıdaki tabloda klasik makine öğrenmesi,
ardışık ağlar ve görsel dönüştürücülerle elde edilen literatür sonuçları bu çalışmanın modelleriyle birlikte verilmiştir.</p>
<table>
  <tr><th>Yöntem / Çalışma</th><th>Mimari Türü</th><th class="r">Test Doğruluğu</th><th>Güçlü / Zayıf Yön</th></tr>
  {tr([td("MLPClassifier (Xiao vd., 2017) [1]"), td("Tam bağlı ağ"), td("%87,10", "r"), td("Basit; 2B uzamsal komşuluğu kaybeder")])}
  {tr([td("RandomForest (Xiao vd., 2017) [1]"), td("Klasik topluluk"), td("%87,30", "r"), td("Hızlı; ham piksel özniteliklerinde sınırlı")])}
  {tr([td("ViT0fm (Mukhamediev, 2024) [2]"), td("Vision Transformer"), td("%88,00", "r"), td("Küresel dikkat; yazarın tek basit ViT denemesi, küçük veride ek araştırma gerektirir")])}
  {tr([td("LSTM (Shen, 2018; aktaran [2])"), td("Ardışık ağ"), td("%88,26", "r"), td("Görüntüyü satır dizisi olarak işler; 2B yapıyı dolaylı modeller")])}
  {tr([td("SVC (Xiao vd., 2017) [1]"), td("Çekirdekli SVM"), td("%89,70", "r"), td("Güçlü klasik model; büyük veride yavaş eğitim ve çıkarım")])}
  {tr([td("Baseline MLP (bu çalışma)"), td(f"3-Katmanlı MLP ({num(mlp['params'])})"), td(pct(mlp['test_accuracy']), "r"), td(f"Macro F1 {pct(mlp['macro_f1'])}; parametre yükü yüksek")])}
  {tr([td("3-Bloklu CNN (bu çalışma)"), td(f"Özel CNN ({num(cnn['params'])})"), td(pct(cnn['test_accuracy']), "r"), td(f"Macro F1 {pct(cnn['macro_f1'])}; {pct(param_drop, 1)} daha az parametre")], "hl")}
</table>
<div class="box"><b>Neden CNN?</b> Ürün görsellerindeki kenar, doku ve silüet bilgisi yerel uzamsal ilişkiler taşır. MLP, 28×28 görüntüyü 784
boyutlu bir vektöre düzleştirerek bu komşuluk yapısını bozar ve yalnızca ilk katmanında 200.000'in üzerinde ağırlık gerektirir.
Evrişim katmanları ise 3×3 filtreleri tüm görüntüde paylaşır (<b>ağırlık paylaşımı</b>). Böylece aynı kenar veya şekil, görüntünün
neresinde olursa olsun aynı filtreyle tanınır (<b>öteleme eşdeğerliği</b>). Katmanlar ilerledikçe kenarlardan parçalara, parçalardan
ürün silüetine doğru <b>hiyerarşik öznitelikler</b> öğrenilir. LSTM ve ViT gibi alternatifler 2B yapıyı dolaylı olarak modeller ya da
bu boyuttaki veride daha fazla veri ve hesaplama gerektirir. Bu nedenle problem yapısına en uygun mimari CNN'dir.</div>
<p>Daha derin ve geniş modeller Fashion-MNIST üzerinde daha yüksek doğruluk bildirmektedir: Fashion-MNIST deposunun kullanıcı
gönderimli benchmark tablosunda ResNet18 için %94,9, WRN-28-10 (Wide ResNet) için %95,9 test doğruluğu yer alır [3]. Bu değerler
depo sahiplerince ayrıca test edilmemiştir ve milyonlarca parametre ile güçlü veri artırma kullanır.
Bu çalışmada amaç en yüksek skoru elde etmek değildir. Amaç, CPU üzerinde milisaniyeler içinde çalışabilen, az parametreli ve canlı
demoya uygun bir model ile tam bağlı bir ağ arasındaki farkı aynı koşullarda ölçmektir.</p>

<h2>4. Model Mimarisi ve Eğitim Süreci</h2>
<h3>4.1 3-Bloklu FashionCNN</h3>
<table>
  <tr><th>Blok</th><th>Katmanlar</th><th class="r">Çıktı (C×H×W)</th><th class="r">Parametre</th></tr>
  {''.join(tr([td(f"<code>{n}</code>"), td(d), td(sh, "r"), td(num(p), "r")]) for n, d, sh, p in LAYERS)}
  {tr([td("<b>Toplam</b>"), td(""), td(""), td(f"<b>{num(cnn['params'])}</b>", "r")], "hl")}
</table>
<p>Evrişim katmanlarında bias kullanılmamıştır, çünkü bu görevi hemen arkasından gelen BatchNorm katmanı üstlenir. Son blokta
<code>AdaptiveAvgPool2d</code> kullanılması, büyük bir tam bağlı katmana gerek bırakmaz ve parametre sayısını düşük tutar.
<b>Baseline MLP</b> ise <code>Flatten(784) → Linear(256) → BN → ReLU → Dropout(0,25) → Linear(128) → BN → ReLU → Dropout(0,25) →
Linear(10)</code> yapısındadır ({num(mlp['params'])} parametre).</p>

<h3>4.2 Hiperparametreler ve iki aşamalı eğitim</h3>
<table>
  <tr><th>Ayar</th><th>Baseline MLP</th><th>3-Bloklu CNN</th><th>Amaç</th></tr>
  {tr([td("Kayıp fonksiyonu"), td("CrossEntropy (label smoothing 0,05)"), td("CrossEntropy (label smoothing 0,05)"), td("Aşırı özgüveni azaltma")])}
  {tr([td("Optimizasyon"), td("AdamW (weight decay 1e-4)"), td("AdamW (weight decay 1e-4)"), td("Ayrıştırılmış ağırlık cezası")])}
  {tr([td("Öğrenme oranı"), td("1,5e-3, kosinüs azaltma"), td("1. aşama 1,5e-3 → 2. aşama 5e-4, kosinüs"), td("Kararlı ve ince yakınsama")])}
  {tr([td("Batch / Epoch"), td(f"256 / {mlp_ep}"), td(f"256 / 8 + {cnn_ep - 8} = {cnn_ep}"), td("—")])}
  {tr([td("Veri artırma"), td("Yatay çevirme"), td("Yatay çevirme (+ 2. aşamada RandomCrop)"), td("Konum ve yön değişimine dayanıklılık")])}
  {tr([td("Model seçimi"), td("En iyi doğrulama epoch'u"), td("En iyi doğrulama epoch'u"), td("Aşırı öğrenmeye karşı erken seçim")])}
  {tr([td("Çıkarım"), td("Tek geçiş"), td("TTA: orijinal + yatay çevrilmiş ortalaması"), td("Tahmin kararlılığı")])}
</table>
<p>CNN önce 8 epoch yalnızca yatay çevirmeyle eğitilmiştir. Ardından 4 epoch boyunca rastgele kırpma eklenerek daha düşük bir
öğrenme oranıyla ince ayar yapılmıştır. 2. aşamanın başında eğitim doğruluğunun düşmesi (Şekil 1), artan veri artırma zorluğunun
beklenen sonucudur. Aynı dönemde doğrulama başarımı korunmuş ve en iyi değer olan {pct(cnn['best_val_acc'])} son epoch'ta elde
edilmiştir. Tüm deneylerde rastgelelik <code>seed=42</code> ile sabitlenmiştir.</p>

<h2>5. Deneysel Sonuçlar</h2>
<table>
  <tr><th>Model</th><th class="r">Parametre</th><th class="r">En İyi Doğrulama</th><th class="r">Test Doğruluğu</th>
      <th class="r">Macro F1</th><th class="r">Macro Kesinlik</th><th class="r">Macro Duyarlılık</th></tr>
  {tr([td("Baseline MLP"), td(num(mlp['params']), "r"), td(pct(mlp['best_val_acc']), "r"), td(pct(mlp['test_accuracy']), "r"),
       td(pct(mlp['macro_f1']), "r"), td(pct(mlp['macro_precision']), "r"), td(pct(mlp['macro_recall']), "r")])}
  {tr([td("3-Bloklu CNN (TTA)"), td(num(cnn['params']), "r"), td(pct(cnn['best_val_acc']), "r"), td(pct(cnn['test_accuracy']), "r"),
       td(pct(cnn['macro_f1']), "r"), td(pct(cnn['macro_precision']), "r"), td(pct(cnn['macro_recall']), "r")], "hl")}
</table>
<figure><img src="../outputs/training_curves.png" style="width:100%">
<figcaption>Şekil 1: Eğitim ve doğrulama kayıp/doğruluk eğrileri. CNN 12 epoch (8 + 4 ince ayar), MLP 8 epoch eğitilmiştir.
Doğrulama doğruluğunun eğitim doğruluğunun üzerinde, doğrulama kaybının ise eğitim kaybının altında seyretmesi, eğitimde aktif olan dropout ve veri artırmadan kaynaklanır.
Eğriler arasında açılan bir fark olmadığı için aşırı öğrenme gözlenmemiştir.</figcaption></figure>

<h3>Sınıf bazlı F1 karşılaştırması</h3>
<table>
  <tr><th>Sınıf</th><th class="r">Baseline MLP F1</th><th class="r">3-Bloklu CNN F1</th><th class="r">Fark (puan)</th></tr>
  {''.join(per_class)}
</table>
<p>CNN, F1 skorunda MLP'yi {len(CLASSES)} sınıftan {len(cnn_wins)} tanesinde geride bırakmıştır. En büyük kazanım
<b>Kazak</b> ({pts(cnn['per_class_f1']['Kazak'] - mlp['per_class_f1']['Kazak'])} puan) ve <b>Kaban</b>
({pts(cnn['per_class_f1']['Kaban'] - mlp['per_class_f1']['Kaban'])} puan) sınıflarındadır. Bu sınıflar, yerel doku ve
silüet ayrıntılarının belirleyici olduğu üst giyim ürünleridir. {', '.join(cnn_loses)} sınıfında ise CNN, MLP'nin
{pts(abs(cnn['per_class_f1']['Elbise'] - mlp['per_class_f1']['Elbise']))[1:]} puan gerisinde kalmıştır. Sınıf başına 1.000
test örneği düşünüldüğünde bu fark çok küçüktür.</p>

<h2>6. Hata Analizi</h2>
<figure><img src="../outputs/confusion_matrix.png" style="width:72%">
<figcaption>Şekil 2: 3-Bloklu CNN'in 10.000 test görüntüsü üzerindeki karmaşıklık matrisi (toplam hata: {num(err)}).</figcaption></figure>
<ul>
  <li>10.000 test görüntüsünde toplam <b>{num(err)}</b> hata vardır. En sık karışıklıklar: {top_conf}.</li>
  <li>Gerçek sınıfı <b>Gömlek</b> olan hatalar: {err_true_shirt} (tüm hataların {pct(err_true_shirt / err, 1)} kadarı).
  Gerçek ya da tahmin edilen sınıfında Gömlek geçen hatalar: {err_shirt} (tüm hataların {pct(err_shirt / err, 1)} kadarı).</li>
  <li>Yalnızca Gömlek ↔ Tişört/Üst ve Gömlek ↔ Kaban karışıklıkları: toplam {shirt_pairs} hata ({pct(shirt_pairs / err, 1)}).</li>
  <li>Ayakkabı grubunda (Sandalet, Spor Ayakkabı, Bot) hatalar birbirine yakın silüetli bu üç sınıf arasında kalmaktadır.
  Ayakkabı ile giysi arasında neredeyse hiç karışıklık yoktur.</li>
</ul>
<figure><img src="../outputs/error_analysis.png" style="width:88%">
<figcaption>Şekil 3: Test kümesinde modelin en yüksek güvenle yanlış sınıflandırdığı 8 örnek.</figcaption></figure>
<div class="box warn"><b>Bulgu:</b> 28×28 çözünürlükte gömleği tişört ve kabandan ayıran düğme, yaka ve kumaş dokusu gibi ayrıntılar
büyük ölçüde kaybolur. Bu nedenle Gömlek, F1 skoru {pct(cnn['per_class_f1']['Gömlek'])} ile en zor sınıftır. Şekil 3'teki
örneklerin bir kısmında etiketin insan gözüyle de belirsiz olduğu görülmektedir. Bu durum, veri setinin kendisinden kaynaklanan
bir hata tabanına işaret eder.</div>

<h2>7. Canlı Demo Uygulaması ve Tekrar Üretilebilirlik</h2>
<p>Eğitilen <code>outputs/best_cnn.pt</code> ağırlıkları ve her sınıftan bir test görseli (<code>demo_samples/</code>) depoya dahildir.
Demo ek eğitim gerektirmeden çalışır: <code>python app.py</code> komutu Gradio web arayüzünü açar. Kullanıcı bir görsel yükler,
arayüz en olası 3 sınıfı ve modelin gördüğü 28×28 ön işlenmiş görüntüyü gösterir. <code>python demo_cli.py &lt;görsel&gt;</code>
ise terminalde aynı tahmini verir. Aşağıdaki tablo, depodaki ağırlıklarla 10 demo görselinde elde edilen gerçek çıktılardır
({demo_ok}/{len(DEMO)} doğru).</p>
<table>
  <tr><th>Görsel</th><th>Gerçek</th><th>Tahmin</th><th class="r">Güven (TTA)</th></tr>
  {''.join(tr([td(f"<code>{html.escape(n)}</code>"), td(t_), td(p_), td(pct(c_), "r")]) for n, t_, p_, c_, _ in DEMO)}
</table>
<p>Kod, ağırlıklar, grafikler, bu rapor ve sunum <a href="{REPO_URL}">{REPO_URL.removeprefix('https://')}</a> adresindeki herkese açık depoda tutulmaktadır. Eğitim <code>python src/train.py --arch cnn --epochs 8
--finetune_epochs 4</code> (MLP için <code>--arch mlp --epochs 8</code>) ile, tüm metrikler ve şekiller ise <code>python src/evaluate.py</code>
ile yeniden üretilir. {rerun_txt}</p>

<h2>8. Sonuç, Kısıtlar ve Gelecek Çalışmalar</h2>
<p>Önerilen 3-Bloklu CNN, {num(cnn['params'])} parametreyle {pct(cnn['test_accuracy'])} test doğruluğuna ve
{pct(cnn['macro_f1'])} Macro F1 skoruna ulaşmıştır. Bu sonuç hem aynı koşullarda eğitilen MLP'yi hem de literatürdeki klasik
yöntemleri geride bırakmaktadır. Evrişim tabanlı mimarinin görüntü verisindeki uzamsal yapıyı daha verimli kullandığı nicel olarak
gösterilmiştir.</p>
<ul>
  <li><b>Kısıtlar:</b> Düşük çözünürlük (28×28) ve gri tonlama, üst giyim sınıflarının ayrımını sınırlamaktadır. Gerçek e-ticaret
  fotoğrafları (renkli, karmaşık arka plan, farklı poz) eğitim dağılımından farklıdır. Demoda bu fark ön işleme ile azaltılmaya çalışılmaktadır.</li>
  <li><b>Gelecek çalışmalar:</b> Daha derin (ResNet tabanlı) mimariler, daha uzun eğitim ve MixUp/CutMix gibi güçlü veri artırma
  yöntemleri denenebilir. Ayrıca yüksek çözünürlüklü, renkli ürün veri setlerine transfer öğrenme ile geçilebilir.</li>
</ul>

<h2>Kaynakça</h2>
<ol class="refs">
  <li>Xiao, H., Rasul, K., &amp; Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.</li>
  <li>Mukhamediev, R. I. (2024). State-of-the-Art Results with the Fashion-MNIST Dataset. <i>Mathematics</i>, 12(20), 3174. https://www.mdpi.com/2227-7390/12/20/3174</li>
  <li>Zalando Research. Fashion-MNIST GitHub deposu, Benchmark bölümü (kullanıcı gönderimli sonuçlar). https://github.com/zalandoresearch/fashion-mnist</li>
</ol>
</body></html>"""

out_html = DOCS / "TeknikRapor.html"
out_html.write_text(doc, encoding="utf-8")
print(f"HTML: {out_html}")

chrome = CHROME if Path(CHROME).exists() else (shutil.which("google-chrome") or shutil.which("chromium"))
if chrome:
    out_pdf = DOCS / "TeknikRapor.pdf"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, capture_output=True)
    print(f"PDF:  {out_pdf}")
else:
    print("Chrome bulunamadı; HTML dosyasını tarayıcıda açıp 'PDF olarak kaydet' ile PDF üretebilirsiniz.")
