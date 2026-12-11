<div align="center">

<img src="assets/banner.svg" alt="Turkish E-Commerce Sentiment Analysis with Transformers" width="100%" />

<br /><br />

<a href="https://www.kaggle.com/code/themuhammedguler/turkish-e-commerce-sentiment-analysis">
  <img src="https://img.shields.io/badge/Kaggle-View%20Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle Notebook" />
</a>
<a href="https://colab.research.google.com/github/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis/blob/main/turkish_ecommerce_sentiment_analysis.ipynb">
  <img src="https://img.shields.io/badge/Colab-Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" />
</a>
<a href="https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari">
  <img src="https://img.shields.io/badge/Dataset-Kaggle-0F172A?style=for-the-badge&logo=kaggle&logoColor=20BEFF" alt="Kaggle Dataset" />
</a>
<br />
<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
<img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
<img src="https://img.shields.io/badge/Transformers-v4%20%26%20v5-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Transformers" />
<a href="LICENSE">
  <img src="https://img.shields.io/badge/License-MIT-10B981?style=flat-square" alt="MIT License" />
</a>

<br /><br />

<p>
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.tr.md">Türkçe</a>
</p>

<p>
  <a href="#-benchmark-results">Benchmark Results</a> &nbsp;•&nbsp;
  <a href="#-pipeline-architecture">Architecture</a> &nbsp;•&nbsp;
  <a href="#-dataset--eda">Dataset &amp; EDA</a> &nbsp;•&nbsp;
  <a href="#-reproducibility-card">Hyperparameters</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#-live-inference">Inference</a>
</p>

</div>

---

## 📌 Overview

A reproducible, leak-free NLP benchmark comparing three Transformer architectures for **3-class sentiment classification** (`Negative`, `Positive`, `Neutral`) on real Turkish e-commerce customer reviews:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Winning Architecture** | **`dbmdz/bert-base-turkish-cased` (BERTurk)** | Domain-specific Turkish BERT |
| **Best Hold-Out Accuracy** | **93.02%** | Evaluated on `2,020` unseen reviews |
| **Best Hold-Out Macro-F1** | **0.8632** | Imbalance-aware metric across 3 classes |
| **Clean Dataset Size** | **13,464 reviews** | Deduplicated & conflict-free (`15,170` raw) |
| **Training Speedup** | **1.7× faster than XLM-RoBERTa** | `279.9s` vs. `476.0s` on Kaggle GPU |

---

## 🏆 Benchmark Results

All three architectures were trained on identical stratified splits (`Train: 9,424` · `Val: 2,020` · `Test: 2,020`) with their **own native tokenizers**, dynamic batch padding (`max_length=128`), and `fp16` mixed precision on Kaggle GPU. Best epoch checkpoints and the winning model were selected strictly by **Validation Macro-F1**.

| Rank | Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Train Time |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **`dbmdz/bert-base-turkish-cased`** | **93.02%** | **0.8562** | **0.8714** | **0.8632** | `279.9s` |
| 🥈 | `xlm-roberta-base` | 91.44% | 0.8332 | 0.8510 | 0.8412 | `476.0s` |
| 🥉 | `distilbert-base-multilingual-cased` | 88.42% | 0.7940 | 0.8021 | 0.7979 | `247.3s` |

> [!TIP]
> **Key Takeaway:** Domain-specific **BERTurk** outperforms multilingual **XLM-RoBERTa** by **+2.20 Macro-F1 points** (+1.58% Accuracy) while training **1.7× faster**, and surpasses **DistilBERT-multilingual** by **+6.53 Macro-F1 points**.

<p align="center">
  <img src="assets/model_comparison.png" alt="Transformer Benchmark Comparison" width="92%" />
</p>

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>15,170 reviews"] --> B["Deduplication &<br/>Conflict Removal<br/>13,464 clean"]
    B --> C["Stratified Split<br/>70 / 15 / 15<br/>0% leakage"]
    C --> D["Per-Model AutoTokenizer<br/>Dynamic Padding (max 128)"]
    D --> E["Fine-Tuning (FP16)<br/>BERTurk · XLM-R · DistilBERT"]
    E --> F["Selection by<br/>Val Macro-F1"]
    F --> G["Hold-Out Test,<br/>Error Analysis &<br/>Saved Best Model"]
```

### Key Engineering Principles
- **Zero Data Leakage:** Drops **1,606 exact duplicate rows** and **50 unique reviews with conflicting sentiment labels** (100 rows) *before* stratified splitting, enforced via explicit disjoint-set assertions.
- **Fair Per-Model Tokenization:** Each model reloads its own `AutoTokenizer` inside the benchmark loop so every architecture receives valid vocabulary IDs and special tokens.
- **Cased-Transformer Fidelity:** Preserves Turkish casing (`İ/ı/Ö/Ü/Ş/Ç/Ğ`) and sentiment-bearing punctuation (`!`, `?`) rather than destructively lowercasing for cased Transformers.
- **Imbalance-Aware Selection:** Prioritizes **Macro-F1** so the minority `Neutral` class (9.3%) is properly weighted alongside `Negative` and `Positive`.
- **Portable & Modern:** Tested on Hugging Face `transformers` v5 (Kaggle GPU) and compatible with v4.46+, resolving the dataset seamlessly across Kaggle Input, local files, and `kagglehub`.

---

## 📊 Dataset & EDA

Dataset source: [mujdatcabuk/eticaret-urun-yorumlari](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/class_distribution.png" alt="Class Distribution" width="100%" />
      <br /><sub><b>Class Distribution</b> — Clear minority Neutral class (9.3%)</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/review_length_distribution.png" alt="Review Length Distribution" width="100%" />
      <br /><sub><b>Review Length Distribution</b> — 99th percentile is 53 words</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>🔍 Expand Detailed Class Breakdown &amp; Most Frequent Terms by Sentiment</b></summary>

<br />

| Split / Class | Count | Share |
| :--- | :---: | :---: |
| 🔴 **Negative (`0` — Olumsuz)** | 6,450 | 47.9% |
| 🟢 **Positive (`1` — Olumlu)** | 5,762 | 42.8% |
| 🔵 **Neutral (`2` — Nötr)** | 1,252 | 9.3% |
| **Total Clean Dataset** | **13,464** | **100.0%** |
| Train / Validation / Test (Stratified) | 9,424 / 2,020 / 2,020 | 70% / 15% / 15% |

Context-dependent words such as `tavsiye` (*"tavsiye ederim"* vs. *"tavsiye etmiyorum"*) and `güzel` appear frequently in both positive and negative classes—illustrating why contextual Transformer representations outperform bag-of-words baselines on Turkish e-commerce text.

<p align="center">
  <img src="assets/top_words_by_sentiment.png" alt="Top 12 Most Frequent Terms by Sentiment Class" width="96%" />
</p>

</details>

---

## ⚙️ Reproducibility Card

| Parameter | Setting | Rationale |
| :--- | :--- | :--- |
| **Random Seed** | `42` | Applied across Python, NumPy, PyTorch, and `transformers` |
| **Split Strategy** | Stratified `70 / 15 / 15` | Preserves 9.3% `Neutral` share across all splits |
| **Max Sequence Length** | `128` tokens | Covers >99% of reviews (99th pct = 53 words) |
| **Padding Strategy** | `DataCollatorWithPadding` | Dynamic batch padding (4–5× faster than static 512) |
| **Batch Size** | `16` train / `32` eval | Balanced throughput and stability on Kaggle GPU |
| **Epochs & LR** | `3` epochs · `2e-5` | Standard AdamW fine-tuning with `0.01` weight decay |
| **LR Warmup** | `10%` of total steps | Computed as integer `warmup_steps` (`transformers` v4 & v5 safe) |
| **Mixed Precision** | `fp16` (auto on CUDA) | Accelerates GPU training with negligible metric impact |
| **Best Model Criterion** | Validation Macro-F1 | Unbiased selection without peeking at the hold-out test set |

---

## 🚀 Quick Start

### 1. Run on Kaggle (Recommended)
Open the published notebook directly at **[Kaggle — Turkish E-Commerce Sentiment Analysis](https://www.kaggle.com/code/themuhammedguler/turkish-e-commerce-sentiment-analysis)** and click **Copy & Edit**, or upload [`turkish_ecommerce_sentiment_analysis.ipynb`](turkish_ecommerce_sentiment_analysis.ipynb) manually:
1. Attach **`mujdatcabuk/eticaret-urun-yorumlari`** via **Add Input**.
2. Enable **GPU (T4 x2 or P100)** and set **Internet ON** under **Notebook Settings**.
3. Click **Save & Run All**.

### 2. Run on Google Colab
Click the **Open in Colab** badge at the top, select **T4 GPU**, and run all cells. The dataset downloads automatically via `kagglehub`.

### 3. Run Locally
```bash
git clone https://github.com/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis.git
cd Turkish-Ecommerce-Sentiment-Analysis
pip install -r requirements.txt
jupyter notebook turkish_ecommerce_sentiment_analysis.ipynb
```

---

## 💬 Live Inference

After training, the winning BERTurk checkpoint and tokenizer are exported to `./saved_model/best_model` with readable label mappings (`Negative (Olumsuz)`, `Positive (Olumlu)`, `Neutral (Nötr)`).

### Sample Turkish Reviews Tested in Section 8
| Sample Turkish Review | Expected Sentiment |
| :--- | :---: |
| *"Ürün beklediğimden çok daha kaliteli geldi, kargo da ertesi gün teslim etti. Kesinlikle tavsiye ederim!"* | 🟢 **Positive (Olumlu)** |
| *"Tam bir hayal kırıklığı. Kutu ezilmiş, ürün bozuk çıktı ve satıcı iade kabul etmiyor."* | 🔴 **Negative (Olumsuz)** |
| *"Fiyatına göre idare eder, ne çok iyi ne çok kötü. Standart bir ürün."* | 🔵 **Neutral (Nötr)** |
| *"Kumaşı güzel ama kalıbı biraz dar, bir beden büyük alınabilir."* | 🔵 **Neutral / Mixed** |

### Load & Predict with Hugging Face `pipeline`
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
<summary><b>📁 Repository Structure</b></summary>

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

## 📄 Attribution & License

- **Dataset:** [E-Ticaret Ürün Yorumları](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari) by Müjdat Çabuk on Kaggle (raw CSV files are excluded via `.gitignore` and fetched automatically at runtime).
- **License:** Distributed under the [MIT License](LICENSE).
