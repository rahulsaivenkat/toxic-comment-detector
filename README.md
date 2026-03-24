# 🔍 Toxic Comment Detector
### AI-Powered Multi-Label NLP Classification System

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange?style=for-the-badge&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?style=for-the-badge&logo=streamlit)
![Groq](https://img.shields.io/badge/Groq_AI-Powered-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

---

## 🌟 What Makes This Project Unique

Unlike typical toxic comment classifiers that simply flag content, this project goes one step further — it **explains WHY a comment is toxic** using Groq AI. This gives users meaningful, educational feedback rather than just a yes/no label.

> 💬 *"You are the worst person alive"*
> 
> ⚠️ **Detected:** Toxic · Insult (87% confidence)
> 
> 🧠 **AI Explanation:** *"This comment contains a direct personal attack. The phrase 'worst person' directed at an individual is a strong indicator of insult-type toxicity, targeting the person's worth rather than their actions."*

---

## 📌 Problem Statement

Online platforms receive millions of comments daily. Manual moderation is impossible at scale. This project builds an automated multi-label classifier that can:

- Detect **6 types** of toxic content simultaneously
- Provide **confidence scores** for each category
- **Explain the reasoning** behind each detection using AI
- Help platforms maintain **healthier online communities**

---

## 🏷️ Toxicity Categories

| Category | Description | % in Dataset |
|----------|-------------|--------------|
| `toxic` | General toxicity | 9.6% |
| `severe_toxic` | Extreme toxicity | 1.0% |
| `obscene` | Obscene language | 5.3% |
| `threat` | Threatening language | 0.3% |
| `insult` | Personal insults | 4.9% |
| `identity_hate` | Identity-based hate | 0.9% |

---

## 📊 Key Insights from EDA

After analyzing **159,571 real Wikipedia comments**, here are the most important discoveries:

> 💡 **Insight 1 — Severe Class Imbalance**
> 89.83% of all comments are completely clean. Only ~10% contain any form of toxicity. This means a naive model that always predicts "clean" would still be 90% accurate — but completely useless. We handled this with `class_weight='balanced'`.

> 💡 **Insight 2 — Toxic Comments Are Shorter**
> Clean comments average significantly more characters than toxic ones. Insults and threats tend to be short and sharp, while meaningful discussions are longer and more detailed.

> 💡 **Insight 3 — Multi-Label Reality**
> 9,865 comments carry more than one toxic label simultaneously. A single comment can be both `obscene` AND `insult` AND `toxic` at the same time — making this a true multi-label problem, not simple binary classification.

> 💡 **Insight 4 — Insult & Obscene Are Highly Correlated**
> These two categories appear together most frequently. People using obscene language are very likely also being insulting at the same time.

> 💡 **Insight 5 — Preprocessing Reduces Noise by 44.9%**
> After removing URLs, punctuation, stopwords and applying stemming, text size reduced by 44.9%. Nearly half of raw text was noise that could confuse the model.

---

## 📈 Model Performance

| Label | F1 Score (Before) | F1 Score (After) | ROC-AUC | Improvement |
|-------|-------------------|------------------|---------|-------------|
| `toxic` | 0.7620 | 0.7507 | 0.9714 | Stable ✅ |
| `severe_toxic` | 0.3502 | 0.4395 | 0.9805 | +0.089 🟢 |
| `obscene` | 0.7837 | 0.7903 | 0.9855 | +0.006 🟢 |
| `threat` | 0.3200 | 0.3624 | 0.9879 | +0.042 🟢 |
| `insult` | 0.6529 | 0.6952 | 0.9755 | +0.042 🟢 |
| `identity_hate` | 0.3495 | 0.4030 | 0.9725 | +0.054 🟢 |

> 🏆 All ROC-AUC scores above **0.97** — considered outstanding in industry standards.

---

## ✨ Features

- 🔍 **Multi-Label Detection** — Identifies multiple toxicity types in a single comment
- 📊 **Confidence Scores** — Visual progress bars showing prediction confidence per label
- 🧠 **AI-Powered Explanations** — Groq AI explains exactly why a comment was flagged
- ⚡ **Real-Time Analysis** — Instant predictions on any text input
- 🎨 **Clean UI** — Built with Streamlit for a smooth user experience

---

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.8+ |
| **Data Analysis** | pandas, NumPy |
| **Visualization** | matplotlib, seaborn, WordCloud |
| **NLP** | NLTK, TF-IDF Vectorizer |
| **Machine Learning** | scikit-learn, Logistic Regression |
| **AI Explanation** | Groq API (llama-3.1-8b-instant) |
| **Web App** | Streamlit |
| **Deployment** | Streamlit Cloud |
| **Version Control** | Git & GitHub |

---

## 📦 Dataset

**Jigsaw Toxic Comment Classification Challenge** by Google/Jigsaw

- 🔗 [Kaggle Dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
- 📏 159,571 Wikipedia talk page comments
- 🏷️ 6 toxicity labels per comment
- ✅ Real-world data used in Google production systems

---

## 📁 Project Structure

```
toxic-comment-detector/
│
├── 📁 data/
│   └── train.csv                  # Jigsaw dataset
│
├── 📁 notebooks/
│   ├── 01_eda.ipynb               # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb     # Text Preprocessing
│   ├── 03_modeling.ipynb          # Model Training & Evaluation
│   └── 04_improvement.ipynb       # Model Improvement
│
├── 📁 app/
│   ├── app.py                     # Streamlit web application
│   └── .streamlit/
│       └── secrets.toml           # API keys (not committed)
│
├── 📁 models/
│   ├── tfidf_vectorizer.pkl       # Saved TF-IDF vectorizer
│   └── improved_model_*.pkl       # 6 saved ML models
│
├── 📁 src/
│   ├── preprocess.py              # Text cleaning functions
│   └── model.py                   # Model training utilities
│
├── 📄 requirements.txt
└── 📄 README.md
```

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/rahulsaivenkat/toxic-comment-detector.git
cd toxic-comment-detector
```

### 2. Create and activate virtual environment
```bash
python -m venv toxic-env
toxic-env\Scripts\activate       # Windows
source toxic-env/bin/activate    # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key
Create `app/.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your-groq-api-key-here"
```

### 5. Download the dataset
Download `train.csv` from [Kaggle](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) and place it in the `data/` folder.

### 6. Run the notebooks in order
```
notebooks/01_eda.ipynb
notebooks/02_preprocessing.ipynb
notebooks/03_modeling.ipynb
notebooks/04_improvement.ipynb
```

### 7. Launch the web app
```bash
cd app
streamlit run app.py
```

---

## 🔬 Methodology

```
Raw Text (159,571 comments)
        ↓
Text Preprocessing
  • Lowercasing
  • URL removal
  • Punctuation removal
  • Stopword removal
  • Stemming (Porter Stemmer)
  • 44.9% noise reduction
        ↓
TF-IDF Vectorization
  • 50,000 features
  • Unigrams + Bigrams
  • Sublinear TF scaling
        ↓
Logistic Regression (x6 models)
  • One model per label
  • class_weight='balanced'
  • 80/20 train-test split
        ↓
Predictions + Groq AI Explanation
```

---

## 👤 Author

**Rahul Sai Venkat**

Built as a portfolio project to demonstrate end-to-end NLP and Machine Learning skills — from raw data exploration all the way to a live deployed web application.

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">⭐ If you found this project useful, please give it a star!</p>