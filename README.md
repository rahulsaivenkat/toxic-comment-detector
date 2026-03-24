# 🔍 Toxic Comment Detector

A machine learning NLP project that detects toxic, obscene, threatening 
and hateful comments using the Jigsaw dataset.

## 📌 Problem Statement
Online platforms struggle with toxic content at scale. This project builds 
a multi-label classifier that automatically flags harmful comments across 
6 toxicity categories.

## 🏷️ Toxic Categories
- `toxic` — General toxicity
- `severe_toxic` — Extreme toxicity
- `obscene` — Obscene language
- `threat` — Threatening language
- `insult` — Personal insults
- `identity_hate` — Identity-based hate

## 📊 Key Insights from EDA
- 89.83% of comments are clean — heavily imbalanced dataset
- Toxic comments are shorter than clean ones on average
- Insult and obscene are the most correlated labels
- 9,865 comments carry multiple toxic labels at once

## 🧰 Tech Stack
- Python, pandas, NumPy
- scikit-learn (TF-IDF + Logistic Regression)
- NLTK (text preprocessing)
- Groq AI (explanation feature)
- Streamlit (web app)

## 📦 Dataset
[Jigsaw Toxic Comment Classification — Kaggle](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)

## 🚀 How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Launch the web app
streamlit run app/app.py
```

## 📁 Project Structure
```
toxic-comment-detector/
├── data/              # Dataset files
├── notebooks/         # Jupyter notebooks
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_modeling.ipynb
├── app/               # Streamlit web app
│   └── app.py
├── models/            # Saved ML models
├── requirements.txt
└── README.md
```

## 📈 Model Performance
| Label | F1 Score | ROC-AUC |
|-------|----------|---------|
| toxic | 0.7507 | 0.9714 |
| severe_toxic | 0.4395 | 0.9805 |
| obscene | 0.7903 | 0.9855 |
| threat | 0.3624 | 0.9879 |
| insult | 0.6952 | 0.9755 |
| identity_hate | 0.4030 | 0.9725 |

## ✨ Unique Feature
This app explains **why** a comment is toxic using Groq AI — 
not just flagging it but giving a clear explanation of what 
triggered the detection.

## 👤 Author
Built as a portfolio project to demonstrate NLP and ML skills.