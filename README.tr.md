<div align="center">

<img src="assets/banner.svg" alt="Transformer Modelleri ile Türkçe E-Ticaret Duygu Analizi" width="100%" />

<br /><br />

<a href="https://www.kaggle.com/code/themuhammedguler/turkish-e-commerce-sentiment-analysis">
  <img src="https://img.shields.io/badge/Kaggle-Notebook%20A%C3%A7-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle Notebook" />
</a>
<a href="https://colab.research.google.com/github/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis/blob/main/turkish_ecommerce_sentiment_analysis.ipynb">
  <img src="https://img.shields.io/badge/Colab-Colab%20ile%20A%C3%A7-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Colab ile Aç" />
</a>
<a href="https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari">
  <img src="https://img.shields.io/badge/Veri%20Seti-Kaggle-0F172A?style=for-the-badge&logo=kaggle&logoColor=20BEFF" alt="Kaggle Veri Seti" />
</a>
<br />
<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
<img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
<img src="https://img.shields.io/badge/Transformers-v4%20%26%20v5-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Transformers" />
<a href="LICENSE">
  <img src="https://img.shields.io/badge/Lisans-MIT-10B981?style=flat-square" alt="MIT Lisansı" />
</a>

<br /><br />

<p>
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>Türkçe</strong>
</p>

<p>
  <a href="#-karşılaştırma-sonuçları">Benchmark Sonuçları</a> &nbsp;•&nbsp;
  <a href="#-boru-hattı-mimarisi">Mimari</a> &nbsp;•&nbsp;
  <a href="#-veri-seti-ve-eda">Veri Seti &amp; EDA</a> &nbsp;•&nbsp;
  <a href="#-yeniden-üretilebilirlik-kartı">Hiperparametreler</a> &nbsp;•&nbsp;
  <a href="#-hızlı-başlangıç">Hızlı Başlangıç</a> &nbsp;•&nbsp;
  <a href="#-canlı-tahmin">Canlı Tahmin</a>
</p>

</div>

---

## 📌 Proje Özeti

Gerçek Türkçe e-ticaret müşteri yorumları üzerinde **3 sınıflı duygu analizi** (`Olumsuz`, `Olumlu`, `Nötr`) için üç farklı Transformer mimarisini veri sızıntısından arındırılmış ve adil koşullarda karşılaştıran uçtan uca bir Doğal Dil İşleme (NLP) çalışmasıdır:

| Metrik | Değer | Not |
| :--- | :---: | :--- |
| **Kazanan Mimari** | **`dbmdz/bert-base-turkish-cased` (BERTurk)** | Türkçe derlemler üzerinde eğitilmiş BERT |
| **En Yüksek Test Doğruluğu** | **%93.02** | `2.020` görülmemiş test yorumu üzerinde |
| **En Yüksek Macro-F1** | **0.8632** | 3 sınıf için dengesizliğe duyarlı skor |
| **Temiz Veri Seti** | **13.464 tekil yorum** | Kopya ve çelişkili etiketler temizlendi (`15.170` ham) |
| **Eğitim Hızı Avantajı** | **XLM-RoBERTa'dan 1,7× daha hızlı** | Kaggle GPU'da `279.9s` vs. `476.0s` |

---

## 🏆 Karşılaştırma Sonuçları

Üç modelin tamamı aynı katmanlı bölünmeler (`Eğitim: 9.424` · `Doğrulama: 2.020` · `Test: 2.020`) üzerinde, **kendi yerel tokenizer'ları**, dinamik padding (`max_length=128`) ve `fp16` karma hassasiyet ile Kaggle GPU üzerinde eğitilmiştir. En iyi epoch checkpoint'leri ve kazanan model yalnızca **Doğrulama (Validation) Macro-F1** skoruna göre seçilmiştir.

| Sıra | Model | Test Doğruluğu | Precision (Macro) | Recall (Macro) | F1-Skor (Macro) | Eğitim Süresi |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **`dbmdz/bert-base-turkish-cased`** | **%93.02** | **0.8562** | **0.8714** | **0.8632** | `279.9s` |
| 🥈 | `xlm-roberta-base` | %91.44 | 0.8332 | 0.8510 | 0.8412 | `476.0s` |
| 🥉 | `distilbert-base-multilingual-cased` | %88.42 | 0.7940 | 0.8021 | 0.7979 | `247.3s` |

> [!TIP]
> **Özet Sonuç:** Türkçe'ye özgü **BERTurk**, çok dilli **XLM-RoBERTa** modelini **+2,20 Macro-F1 puanı** (+%1,58 Doğruluk) geride bırakırken **1,7 kat daha hızlı** eğitilmiş; **DistilBERT-multilingual** modeline karşı ise **+6,53 Macro-F1** üstünlük sağlamıştır.

<p align="center">
  <img src="assets/model_comparison.png" alt="Transformer Model Karşılaştırması" width="92%" />
</p>

---

## 🏗️ Boru Hattı Mimarisi

```mermaid
flowchart LR
    A["Ham CSV<br/>15.170 yorum"] --> B["Kopya ve Çelişki<br/>Temizliği<br/>13.464 tekil"]
    B --> C["Katmanlı Bölme<br/>70 / 15 / 15<br/>%0 sızıntı"]
    C --> D["Model Bazlı Tokenizer<br/>Dinamik Padding (max 128)"]
    D --> E["Fine-Tuning (FP16)<br/>BERTurk · XLM-R · DistilBERT"]
    E --> F["Doğrulama Macro-F1<br/>ile En İyi Seçim"]
    F --> G["Test Değerlendirme,<br/>Hata Analizi &<br/>Model Kaydı"]
```

### Öne Çıkan Mühendislik İlkeleri
- **Sıfır Veri Sızıntısı:** Katmanlı bölme işleminden *önce* **1.606 birebir kopya satır** ve **çelişkili etikete sahip 50 tekil yorum** (100 satır) temizlenir; kümeler arası sıfır çakışma `assert` kontrolleriyle garanti altına alınır.
- **Adil Model Bazlı Tokenizasyon:** Her model döngü içinde kendi `AutoTokenizer` sınıfını yükler; böylece tüm mimariler geçerli sözlük ID'leri ve özel token'larıyla eğitilir.
- **Cased Model Uyumluluğu:** Türkçe büyük/küçük harf (`İ/ı/Ö/Ü/Ş/Ç/Ğ`) yapısı ve duygu taşıyan noktalama işaretleri (`!`, `?`) bozulmadan korunur.
- **Dengesizliğe Duyarlı Seçim:** `Nötr` sınıfı (%9,3) azınlıkta olduğu için doğruluk yerine **Macro-F1** önceliklendirilir.
- **Taşınabilir ve Güncel:** Hugging Face `transformers` v5 (Kaggle GPU) ve v4.46+ uyumludur; veri setini Kaggle Input, yerel dizin ve `kagglehub` üzerinden otomatik bulur.

---

## 📊 Veri Seti ve EDA

Veri seti kaynağı: [mujdatcabuk/eticaret-urun-yorumlari](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/class_distribution.png" alt="Sınıf Dağılımı" width="100%" />
      <br /><sub><b>Sınıf Dağılımı</b> — Nötr sınıfı %9,3 ile azınlıkta</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/review_length_distribution.png" alt="Yorum Uzunluğu Dağılımı" width="100%" />
      <br /><sub><b>Yorum Uzunluğu Dağılımı</b> — 99. yüzdelik 53 kelime</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 Detaylı Sınıf Dağılımı ve Duyguya Göre En Sık Kelimeleri Göster</b></summary>

<br />

| Sınıf / Bölüm | Adet | Oran |
| :--- | :---: | :---: |
| 🔴 **Olumsuz (`0` — Negative)** | 6.450 | %47,9 |
| 🟢 **Olumlu (`1` — Positive)** | 5.762 | %42,8 |
| 🔵 **Nötr (`2` — Neutral)** | 1.252 | %9,3 |
| **Toplam Temiz Veri Seti** | **13.464** | **%100,0** |
| Eğitim / Doğrulama / Test (Stratified) | 9.424 / 2.020 / 2.020 | %70 / %15 / %15 |

`tavsiye` (*"tavsiye ederim"* vs. *"tavsiye etmiyorum"*) ve `güzel` gibi bağlama duyarlı kelimelerin hem olumlu hem olumsuz sınıflarda sık geçmesi, Türkçe e-ticaret yorumlarında bağlamı yakalayan Transformer modellerinin üstünlüğünü açıklar.

<p align="center">
  <img src="assets/top_words_by_sentiment.png" alt="Duygu Sınıflarına Göre En Sık 12 Kelime" width="96%" />
</p>

</details>

---

## ⚙️ Yeniden Üretilebilirlik Kartı

| Parametre | Ayar | Gerekçe |
| :--- | :--- | :--- |
| **Rastgelelik Tohumu (Seed)** | `42` | Python, NumPy, PyTorch ve `transformers` genelinde sabit |
| **Bölme Stratejisi** | Katmanlı `70 / 15 / 15` | %9,3 `Nötr` oranını tüm kümelerde korur |
| **Maks. Dizi Uzunluğu** | `128` token | Yorumların %99'undan fazlasını kapsar (99. yüzdelik = 53 kelime) |
| **Padding Stratejisi** | `DataCollatorWithPadding` | Dinamik batch padding (statik 512'ye kıyasla 4–5× daha hızlı) |
| **Batch Boyutu** | `16` eğitim / `32` değerlendirme | Kaggle GPU üzerinde dengeli hız ve kararlılık |
| **Epoch & Öğrenme Oranı** | `3` epoch · `2e-5` | `0.01` weight decay ile standart AdamW fine-tuning |
| **Warmup** | Toplam adımın `%10`'u | `transformers` v4 & v5 uyumlu tam sayı `warmup_steps` |
| **Karma Hassasiyet** | `fp16` (CUDA üzerinde otomatik) | Skor kaybı olmadan GPU eğitimini hızlandırır |
| **En İyi Model Kriteri** | Doğrulama Macro-F1 | Test setine bakmadan yansız model seçimi |

---

## 🚀 Hızlı Başlangıç

### 1. Kaggle Üzerinde Çalıştırma (Önerilen)
Yayınlanan notebook'u doğrudan **[Kaggle — Turkish E-Commerce Sentiment Analysis](https://www.kaggle.com/code/themuhammedguler/turkish-e-commerce-sentiment-analysis)** adresinden açıp **Copy & Edit** ile çalıştırabilir veya [`turkish_ecommerce_sentiment_analysis.ipynb`](turkish_ecommerce_sentiment_analysis.ipynb) dosyasını yükleyebilirsiniz:
1. **Add Input** bölümünden **`mujdatcabuk/eticaret-urun-yorumlari`** veri setini ekleyin.
2. **Notebook Settings** altından **GPU (T4 x2 veya P100)** ve **Internet ON** seçeneklerini etkinleştirin.
3. **Save & Run All** seçeneğine tıklayın.

### 2. Google Colab Üzerinde Çalıştırma
Üstteki **Colab'da Aç** rozetine tıklayın, çalışma zamanını **T4 GPU** olarak seçin ve tüm hücreleri çalıştırın. Veri seti `kagglehub` ile otomatik indirilir.

### 3. Yerel Ortamda Çalıştırma
```bash
git clone https://github.com/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis.git
cd Turkish-Ecommerce-Sentiment-Analysis
pip install -r requirements.txt
jupyter notebook turkish_ecommerce_sentiment_analysis.ipynb
```

---

## 💬 Canlı Tahmin

Eğitim tamamlandığında kazanan BERTurk modeli ve tokenizer'ı okunabilir etiket eşlemeleriyle (`Negative (Olumsuz)`, `Positive (Olumlu)`, `Neutral (Nötr)`) `./saved_model/best_model` dizinine kaydedilir.

### 8. Bölümde Test Edilen Örnek Türkçe Yorumlar
| Örnek Türkçe Yorum | Beklenen Duygu |
| :--- | :---: |
| *"Ürün beklediğimden çok daha kaliteli geldi, kargo da ertesi gün teslim etti. Kesinlikle tavsiye ederim!"* | 🟢 **Positive (Olumlu)** |
| *"Tam bir hayal kırıklığı. Kutu ezilmiş, ürün bozuk çıktı ve satıcı iade kabul etmiyor."* | 🔴 **Negative (Olumsuz)** |
| *"Fiyatına göre idare eder, ne çok iyi ne çok kötü. Standart bir ürün."* | 🔵 **Neutral (Nötr)** |
| *"Kumaşı güzel ama kalıbı biraz dar, bir beden büyük alınabilir."* | 🔵 **Nötr / Karışık** |

### Hugging Face `pipeline` ile Yükleme ve Tahmin
```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="./saved_model/best_model",
    tokenizer="./saved_model/best_model",
)

reviews = [
    "Ürün beklediğimden çok daha kaliteli geldi, kesinlikle tavsiye ederim!",
    "Kutu ezilmiş ve ürün bozuk çıktı, iade ettim.",
    "Fiyatına göre idare eder, ortalama bir ürün.",
]

for review, pred in zip(reviews, classifier(reviews, truncation=True, max_length=128)):
    print(f"{pred['label']} ({pred['score']:.2%}) -> {review}")
```

<details>
<summary><b>📁 Depo Yapısı</b></summary>

```text
Turkish-Ecommerce-Sentiment-Analysis/
├── assets/
│   ├── banner.svg
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── review_length_distribution.png
│   └── top_words_by_sentiment.png
├── turkish_ecommerce_sentiment_analysis.ipynb
├── README.md
├── README.tr.md
├── requirements.txt
├── LICENSE
├── .gitattributes
└── .gitignore
```

</details>

---

## 📄 Atıf ve Lisans

- **Veri Seti:** Kaggle üzerinde Müjdat Çabuk tarafından paylaşılan [E-Ticaret Ürün Yorumları](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari) (ham CSV dosyaları `.gitignore` ile depodan hariç tutulur ve çalışma zamanında otomatik indirilir).
- **Lisans:** Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
