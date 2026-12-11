# Transformer Modelleri ile Türkçe E-Ticaret Duygu Analizi

<p align="left">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Transformers"></a>
  <a href="https://colab.research.google.com/github/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis/blob/main/turkish_ecommerce_sentiment_analysis.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

> **Dil:** [English (README.md)](README.md) | **Türkçe**

Türkçe e-ticaret ürün yorumları üzerinde **3 sınıflı duygu analizi** (`Olumsuz`, `Olumlu`, `Nötr`) gerçekleştiren ve üç farklı Transformer mimarisini adil koşullarda karşılaştıran uçtan uca, tekrarlanabilir (reproducible) bir Doğal Dil İşleme (NLP) çalışmasıdır.

---

## Proje Özeti

- **Görev:** 3 Sınıflı Duygu Sınıflandırması (`0`: Olumsuz, `1`: Olumlu, `2`: Nötr)
- **En Başarılı Model:** **`dbmdz/bert-base-turkish-cased` (BERTurk)** — **%93,02 Test Doğruluğu** | **0,8632 Macro-F1**
- **Karşılaştırılan Modeller:**
  - `dbmdz/bert-base-turkish-cased` (**BERTurk**) — Türkçe metinler üzerinde önceden eğitilmiş BERT modeli
  - `distilbert-base-multilingual-cased` — Hafif ve hızlı çok dilli DistilBERT modeli
  - `xlm-roberta-base` — 100 dilde eğitilmiş çok dilli RoBERTa modeli
- **Veri Seti:** [mujdatcabuk/eticaret-urun-yorumlari](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari) (`15.170` ham yorum → `13.464` tekil, çelişkisiz yorum)
- **Kütüphaneler:** PyTorch, Hugging Face `transformers` & `datasets`, Scikit-Learn, Pandas, Seaborn, Matplotlib, WordCloud

---

## Öne Çıkan Mühendislik İyileştirmeleri

- **Veri Sızıntısından Arındırılmış Akış:** Katmanlı `70 / 15 / 15` bölme işleminden *önce* **1.606 birebir kopya satır** ve **çelişkili etikete sahip 50 tekil yorum** (100 satır) temizlenir; eğitim/doğrulama/test kümeleri arasında sıfır çakışma `assert` kontrolleriyle doğrulanır.
- **Adil Model Bazlı Tokenizasyon:** Her model döngü içinde kendi `AutoTokenizer` sınıfını yükler; böylece her mimari kendi sözlük ID'leri ve özel token'larıyla eğitilir.
- **Cased Model Uyumlu Ön İşleme:** Türkçe `İ`/`I` harflerini bozan zorunlu küçük harf dönüşümü ve duygu taşıyan noktalama (`!`, `?`) silme işlemi uygulanmaz; yalnızca fazla boşluklar normalize edilir.
- **Verimli Dinamik Padding:** Yorumların %99'undan fazlasını kapsayan `max_length=128` (99. yüzdelik 53 kelime) ve `DataCollatorWithPadding` + otomatik GPU `fp16` karma hassasiyet kullanılır.
- **Sınıf Dengesizliğine Duyarlı Seçim:** `Nötr` sınıfının (%9,3) azınlıkta olması nedeniyle en iyi epoch ve kazanan model **Doğrulama (Validation) Macro-F1** skoruna göre seçilir.
- **Taşınabilir Çalıştırma:** **Kaggle Input**, **yerel çalışma dizini** ve **`kagglehub`** (Colab / yerel) ortamlarını otomatik algılar; Colab'a özgü bağımlılık içermez.

---

## Veri Seti ve Keşifsel Veri Analizi (EDA)

Kopya ve çelişkili etiketler temizlendikten sonra veri seti **13.464 tekil yorum** içerir:

| Sınıf / Bölüm | Adet | Oran |
| :--- | :---: | :---: |
| **Olumsuz (`0` — Negative)** | 6.450 | %47,9 |
| **Olumlu (`1` — Positive)** | 5.762 | %42,8 |
| **Nötr (`2` — Neutral)** | 1.252 | %9,3 |
| **Toplam Temiz Veri Seti** | **13.464** | **%100,0** |
| Eğitim / Doğrulama / Test (Stratified) | 9.424 / 2.020 / 2.020 | %70 / %15 / %15 |

### Sınıf Dağılımı
![Sınıf Dağılımı](assets/class_distribution.png)

### Yorum Uzunluğu Dağılımı
![Yorum Uzunluğu Dağılımı](assets/review_length_distribution.png)

### Duygu Sınıflarına Göre En Sık Geçen Kelimeler
`tavsiye` (*"tavsiye ederim"* vs. *"tavsiye etmiyorum"*) ve `güzel` gibi kelimelerin hem olumlu hem olumsuz sınıflarda sık geçmesi, Türkçe e-ticaret yorumlarında bağlamı kavrayabilen Transformer mimarilerinin önemini göstermektedir.

![Duygu Sınıflarına Göre En Sık Kelimeler](assets/top_words_by_sentiment.png)

---

## Model Karşılaştırma Sonuçları

Tüm modeller aynı katmanlı veri bölünmeleri üzerinde (`Eğitim: 9.424`, `Doğrulama: 2.020`, `Test: 2.020`) Kaggle GPU ortamında `3` epoch (`learning_rate=2e-5`, `batch_size=16`, `max_length=128`, dinamik padding, `fp16`) ile eğitilmiş ve en iyi checkpoint Doğrulama Macro-F1 skoruna göre seçilmiştir:

| Model | Test Doğruluğu | Precision (Macro) | Recall (Macro) | F1-Skor (Macro) | Eğitim Süresi |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **`dbmdz/bert-base-turkish-cased`** | **%93.02** | **0.8562** | **0.8714** | **0.8632** | 279.9s |
| 🥈 `xlm-roberta-base` | %91.44 | 0.8332 | 0.8510 | 0.8412 | 476.0s |
| 🥉 `distilbert-base-multilingual-cased` | %88.42 | 0.7940 | 0.8021 | 0.7979 | 247.3s |

> **Özet Sonuç:** Türkçe için özel olarak önceden eğitilmiş **BERTurk**, çok dilli **XLM-RoBERTa** modelini **+2,20 Macro-F1 puanı** (+%1,58 Doğruluk) geride bırakırken **1,7 kat daha hızlı** (279,9s vs. 476,0s) eğitilmiştir; **DistilBERT-multilingual** modeline karşı ise **+6,53 Macro-F1** üstünlük sağlamıştır.

![Model Karşılaştırması](assets/model_comparison.png)

---

## Kurulum ve Çalıştırma

### 1. Kaggle Üzerinde Çalıştırma (Önerilen)
1. [`turkish_ecommerce_sentiment_analysis.ipynb`](turkish_ecommerce_sentiment_analysis.ipynb) dosyasını Kaggle Notebooks'a yükleyin.
2. Sağ panelden **Add Input** diyerek **`mujdatcabuk/eticaret-urun-yorumlari`** veri setini ekleyin.
3. **Notebook Settings** altından GPU hızlandırıcısını (**T4 x2** veya **P100**) açın ve Hugging Face modellerinin indirilebilmesi için **Internet** ayarını **ON** yapın.
4. **Save & Run All** seçeneğine tıklayın.

### 2. Google Colab Üzerinde Çalıştırma
Yukarıdaki **Open in Colab** rozetine tıklayın, çalışma zamanını **T4 GPU** olarak seçin ve tüm hücreleri sırasıyla çalıştırın. Veri seti `kagglehub` ile otomatik indirilecektir.

### 3. Yerel Ortamda Çalıştırma
```bash
git clone https://github.com/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis.git
cd Turkish-Ecommerce-Sentiment-Analysis
pip install -r requirements.txt
jupyter notebook turkish_ecommerce_sentiment_analysis.ipynb
```

---

## Canlı Tahmin (Inference) Örneği

Eğitim tamamlandığında en başarılı model ve tokenizer `./saved_model/best_model` dizinine kaydedilir ve Hugging Face `pipeline` API'si ile doğrudan kullanılabilir:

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

for review, result in zip(reviews, classifier(reviews)):
    print(f"{result['label']} ({result['score']:.2%}) -> {review}")
```

---

## Depo Yapısı

```text
Turkish-Ecommerce-Sentiment-Analysis/
├── assets/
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

---

## Veri Seti Atfı ve Lisans

- **Veri Seti:** Kaggle üzerinde Müjdat Çabuk tarafından paylaşılan [E-Ticaret Ürün Yorumları](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari). Ham CSV dosyaları `.gitignore` ile depodan hariç tutulur ve çalışma zamanında otomatik çözülür.
- **Lisans:** Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
