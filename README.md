# Turkish E-Commerce Sentiment Analysis

Bu proje, Türkçe e-ticaret müşteri yorumları üzerinde duygu analizi (Sentiment Analysis) gerçekleştirmek amacıyla geliştirilmiş kapsamlı bir Doğal Dil İşleme (NLP) çalışmasıdır. Proje kapsamında üç farklı Transformer tabanlı model (`BERTurk`, `DistilBERT` ve `XLM-RoBERTa`) eğitilmiş ve performansları karşılaştırılmıştır.

---

## 📌 Proje Özeti

* **Görev:** 3 Sınıflı Duygu Analizi (`0`: Olumsuz, `1`: Olumlu, `2`: Nötr)
* **Veri Seti:** 15.000+ satırdan oluşan Türkçe e-ticaret ürün yorumları
* **En Başarılı Model:** **`dbmdz/bert-base-turkish-cased` (BERTurk)** (~%93.23 Doğruluk)
* **Kütüphaneler:** Hugging Face `transformers`, `datasets`, PyTorch, Scikit-Learn, Pandas, Seaborn, Matplotlib, WordCloud

---

## 📊 Model Karşılaştırması ve Değerlendirme (Benchmark)

Tüm modeller aynı eğitim (%70), doğrulama (%15) ve test (%15) veri setleri üzerinde 3 epoch ve batch size = 8 parametreleriyle eğitilmiştir:

| Model | Test Doğruluğu (Accuracy) | Precision (Macro) | Recall (Macro) | F1-Skor (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **`dbmdz/bert-base-turkish-cased` (BERTurk)** | **%93.23** | **0.8655** | **0.8739** | **0.8696** |
| 🥈 **`distilbert-base-multilingual-cased`** | %89.63 | 0.8152 | 0.8120 | 0.8135 |
| 🥉 **`xlm-roberta-base`** | %88.44 | 0.8060 | 0.7937 | 0.7989 |

> 💡 **Sonuç:** Türkçe için özel olarak önceden eğitilmiş (domain-specific) **BERTurk**, çok dilli (multilingual) modellere kıyasla belirgin bir performans üstünlüğü sergilemiştir.

---

## 📁 Veri Seti

Veri seti Kaggle üzerinden temin edilmektedir:
* **Kaggle Veri Seti:** [mujdatcabuk/eticaret-urun-yorumlari](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari)
* Dosya boyutu ve GitHub kotaları nedeniyle veri seti depoda tutulmamakta; notebook içerisinde `kagglehub` aracılığıyla veya doğrudan Kaggle Input klasöründen otomatik olarak çekilmektedir.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Kaggle Üzerinde Çalıştırma
* Notebook'u Kaggle'a aktarın.
* Sağ panelden "Add Input" diyerek `mujdatcabuk/eticaret-urun-yorumlari` veri setini ekleyin.
* Kod ortamı otomatik olarak algılayıp veriyi okuyacaktır.

### 2. Google Colab veya Yerel Ortamda Çalıştırma
Gerekli kütüphaneleri yükleyin:
```bash
pip install transformers datasets accelerate torch pandas scikit-learn seaborn matplotlib wordcloud kagglehub
```
Notebook'u sırasıyla çalıştırabilirsiniz; veri seti `kagglehub` ile otomatik indirilecektir.

---

## 📈 Analiz ve Görselleştirmeler
Notebook içerisinde aşağıdaki analizler yer almaktadır:
* Sınıf dağılımı incelemesi (Class Distribution)
* Karakter bazlı yorum uzunluğu dağılımı (Review Length Distribution)
* Her duygu sınıfı için ayrı oluşturulmuş Kelime Bulutları (WordCloud)
* Test seti tahminleri için Karmaşıklık Matrisi (Confusion Matrix)
