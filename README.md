# Turkish E-Commerce Sentiment Analysis with Transformers

<p align="left">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Transformers"></a>
  <a href="https://colab.research.google.com/github/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis/blob/main/turkish_ecommerce_sentiment_analysis.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari"><img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

> **Language:** **English** | [Türkçe (README.tr.md)](README.tr.md)

A reproducible, end-to-end NLP benchmark comparing three Transformer architectures for **3-class sentiment classification** (`Negative`, `Positive`, `Neutral`) on Turkish e-commerce customer reviews.

---

## Project Overview

- **Task:** 3-Class Sentiment Classification (`0`: Negative / *Olumsuz*, `1`: Positive / *Olumlu*, `2`: Neutral / *Nötr*)
- **Best Model:** **`dbmdz/bert-base-turkish-cased` (BERTurk)** — **93.02% Test Accuracy** | **0.8632 Macro-F1**
- **Benchmarked Models:**
  - `dbmdz/bert-base-turkish-cased` (**BERTurk**) — Turkish-specific BERT pretrained on Turkish corpora
  - `distilbert-base-multilingual-cased` — Lightweight multilingual DistilBERT
  - `xlm-roberta-base` — Multilingual RoBERTa pretrained across 100 languages
- **Dataset:** [mujdatcabuk/eticaret-urun-yorumlari](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari) (`15,170` raw reviews → `13,464` unique, conflict-free reviews)
- **Tech Stack:** PyTorch, Hugging Face `transformers` & `datasets`, Scikit-Learn, Pandas, Seaborn, Matplotlib, WordCloud

---

## Key Engineering Highlights

- **Zero Data Leakage:** Drops **1,606 exact duplicate rows** and **50 unique reviews with conflicting sentiment labels** (100 rows) *before* stratified `70 / 15 / 15` splitting, enforced with explicit disjoint-set assertions.
- **Fair Per-Model Tokenization:** Reloads each model's own `AutoTokenizer` inside the benchmark loop so every architecture receives valid vocabulary IDs and special tokens.
- **Cased-Transformer Preservation:** Avoids destructive lowercasing (which breaks Turkish `İ`/`I` casing) and preserves sentiment-bearing punctuation (`!`, `?`).
- **Efficient Dynamic Padding:** Uses `DataCollatorWithPadding` with `max_length=128` (covering >99% of reviews; 99th percentile is 53 words) and automatic GPU `fp16` mixed precision.
- **Imbalance-Aware Model Selection:** Selects best epoch checkpoints and the winning model strictly by **Validation Macro-F1** to account for the minority `Neutral` class (9.3%).
- **Portable Execution:** Automatically resolves the dataset across **Kaggle Input**, **local workspace**, and **`kagglehub`** (Google Colab / local) with zero Colab-only dependencies.

---

## Dataset & Exploratory Data Analysis

After removing exact duplicates and conflicting labels, the clean dataset contains **13,464 unique reviews**:

| Split / Class | Count | Share |
| :--- | :---: | :---: |
| **Negative (`0` — Olumsuz)** | 6,450 | 47.9% |
| **Positive (`1` — Olumlu)** | 5,762 | 42.8% |
| **Neutral (`2` — Nötr)** | 1,252 | 9.3% |
| **Total Clean Dataset** | **13,464** | **100.0%** |
| Train / Validation / Test (Stratified) | 9,424 / 2,020 / 2,020 | 70% / 15% / 15% |

### Class Distribution
![Class Distribution](assets/class_distribution.png)

### Review Length Distribution
![Review Length Distribution](assets/review_length_distribution.png)

### Most Frequent Terms by Sentiment Class
Notice how context-dependent terms such as `tavsiye` (*"tavsiye ederim"* vs. *"tavsiye etmiyorum"*) and `güzel` appear across both positive and negative classes—highlighting why contextual Transformer models are well suited for Turkish e-commerce reviews.

![Top Words by Sentiment](assets/top_words_by_sentiment.png)

---

## Model Benchmark Results

All models were trained on identical stratified splits (`Train: 9,424`, `Val: 2,020`, `Test: 2,020`) for `3` epochs (`learning_rate=2e-5`, `batch_size=16`, `max_length=128`, dynamic padding, `fp16`) on Kaggle GPU, with the best checkpoint selected by Validation Macro-F1:

| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **`dbmdz/bert-base-turkish-cased`** | **93.02%** | **0.8562** | **0.8714** | **0.8632** | 279.9s |
| 🥈 `xlm-roberta-base` | 91.44% | 0.8332 | 0.8510 | 0.8412 | 476.0s |
| 🥉 `distilbert-base-multilingual-cased` | 88.42% | 0.7940 | 0.8021 | 0.7979 | 247.3s |

> **Key Takeaway:** Domain-specific **BERTurk** outperforms multilingual **XLM-RoBERTa** by **+2.20 Macro-F1 points** (+1.58% Accuracy) while training **1.7× faster** (279.9s vs. 476.0s), and beats **DistilBERT-multilingual** by **+6.53 Macro-F1 points**.

![Model Benchmark Comparison](assets/model_comparison.png)

---

## Quick Start

### 1. Run on Kaggle (Recommended)
1. Upload [`turkish_ecommerce_sentiment_analysis.ipynb`](turkish_ecommerce_sentiment_analysis.ipynb) to Kaggle Notebooks.
2. In the right sidebar, click **Add Input** and attach **`mujdatcabuk/eticaret-urun-yorumlari`**.
3. Under **Notebook Settings**, enable a GPU accelerator (**T4 x2** or **P100**) and turn **Internet ON** (required to download pretrained Hugging Face weights).
4. Click **Save & Run All**.

### 2. Run on Google Colab
Click the **Open in Colab** badge at the top of this README, switch the runtime to **T4 GPU**, and run all cells. The dataset is fetched automatically via `kagglehub`.

### 3. Run Locally
```bash
git clone https://github.com/themuhammedguler/Turkish-Ecommerce-Sentiment-Analysis.git
cd Turkish-Ecommerce-Sentiment-Analysis
pip install -r requirements.txt
jupyter notebook turkish_ecommerce_sentiment_analysis.ipynb
```

---

## Inference Example

Once training completes, the winning model and its tokenizer are saved to `./saved_model/best_model` and can be loaded directly with the Hugging Face `pipeline` API:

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

## Repository Structure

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

## Dataset Attribution & License

- **Dataset:** [E-Ticaret Ürün Yorumları](https://www.kaggle.com/datasets/mujdatcabuk/eticaret-urun-yorumlari) by Müjdat Çabuk on Kaggle. Raw CSV files are excluded from Git via `.gitignore` and resolved automatically at runtime.
- **License:** This project is released under the [MIT License](LICENSE).
