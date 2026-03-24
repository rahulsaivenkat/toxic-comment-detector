import streamlit as st
import joblib
import re
import nltk
import os
from groq import Groq
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── NLTK setup ───────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Toxic Comment Detector",
    page_icon="🔍",
    layout="centered"
)

# ── Load models ──────────────────────────────────────────
@st.cache_resource
def load_models():
    models_dir = '../models'
    label_cols = ['toxic', 'severe_toxic', 'obscene',
                  'threat', 'insult', 'identity_hate']
    tfidf = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
    models = {}
    for label in label_cols:
        models[label] = joblib.load(
            os.path.join(models_dir, f'improved_model_{label}.pkl')
        )
    return tfidf, models, label_cols

tfidf, models, label_cols = load_models()

# ── Text cleaning ─────────────────────────────────────────
stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens
              if w not in stop_words and len(w) <= 30]
    return ' '.join(tokens)

# ── Grok explanation ──────────────────────────────────────
def explain_toxicity(comment, detected_labels, confidences):
    client = Groq(
        api_key=st.secrets["GROQ_API_KEY"]
    )

    labels_str = ", ".join([
        f"{l} ({confidences[l]*100:.0f}%)"
        for l in detected_labels
    ])

    prompt = f"""You are a content moderation assistant.

A comment was flagged as toxic. Analyze it and explain clearly why.

Comment: "{comment}"
Detected categories: {labels_str}

Give a short 2-3 sentence explanation of:
1. What makes this comment toxic
2. Which specific words or phrases triggered the detection
3. Which category fits best and why

Be professional and educational, not judgmental."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )
    return response.choices[0].message.content

# ── UI ────────────────────────────────────────────────────
st.title("🔍 Toxic Comment Detector")
st.markdown("Detects toxic, obscene, threatening and hateful comments using Machine Learning.")
st.markdown("---")

comment = st.text_area(
    "Enter a comment to analyze:",
    placeholder="Type or paste a comment here...",
    height=120
)

analyze_btn = st.button("🔍 Analyze Comment", type="primary")

if analyze_btn:
    if not comment.strip():
        st.warning("⚠️ Please enter a comment first!")
    else:
        with st.spinner("Analyzing..."):

            # Clean and vectorize
            cleaned   = clean_text(comment)
            vectorized = tfidf.transform([cleaned])

            # Get predictions and confidences
            predictions   = {}
            confidences   = {}
            detected      = []

            for label in label_cols:
                prob = models[label].predict_proba(vectorized)[0][1]
                pred = int(prob >= 0.5)
                predictions[label] = pred
                confidences[label] = prob
                if pred == 1:
                    detected.append(label)

            st.markdown("---")

            # ── Result ────────────────────────────────────
            if not detected:
                st.success("✅ This comment appears to be clean!")
            else:
                st.error(f"⚠️ Toxic content detected in {len(detected)} categorie(s)!")

            # ── Confidence scores ─────────────────────────
            st.markdown("### 📊 Confidence Scores")
            for label in label_cols:
                conf  = confidences[label]
                color = "🔴" if conf >= 0.5 else "🟢"
                st.markdown(f"{color} **{label.replace('_', ' ').title()}**")
                st.progress(float(conf))
                st.caption(f"{conf*100:.1f}% confidence")

            # ── AI Explanation ────────────────────────────
            if detected:
                st.markdown("---")
                st.markdown("### 🧠 Why is this toxic?")
                with st.spinner("Getting AI explanation..."):
                    try:
                        explanation = explain_toxicity(
                            comment, detected, confidences
                        )
                        st.info(explanation)
                    except Exception as e:
                        st.warning(f"AI explanation unavailable: {e}")

st.markdown("---")
st.caption("Built with scikit-learn, Streamlit & Grok AI")