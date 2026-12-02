import re
import time
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Fake Review Detection Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------------------------------------
# REFERENCE-INSPIRED CLEAN DASHBOARD CSS
# -------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background: linear-gradient(145deg, #eef2f7 0%, #e4e9f2 100%);
        color: #111827;
    }

    /* Top Header */
    .dash-title {
        font-size: 28px;
        font-weight: 700;
        color: #111827;
        margin-bottom: 2px;
    }
    .dash-sub {
        font-size: 13px;
        color: #6b7280;
        margin-bottom: 18px;
    }

    /* Pastel KPI Cards (inspired by reference UI) */
    .kpi-card {
        border-radius: 20px;
        padding: 20px 22px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.7);
        margin-bottom: 12px;
    }
    .kpi-purple {
        background: linear-gradient(180deg, #ece9fc 0%, #dcd6fa 100%);
    }
    .kpi-blue {
        background: linear-gradient(180deg, #e5effa 0%, #d4e5f7 100%);
    }
    .kpi-pink {
        background: linear-gradient(180deg, #f6e8f8 0%, #edd7f2 100%);
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 14px;
        font-weight: 600;
        color: #374151;
        margin-bottom: 10px;
    }
    .kpi-num {
        font-size: 36px;
        font-weight: 800;
        color: #111827;
        line-height: 1.1;
    }
    .kpi-badge {
        display: inline-block;
        margin-top: 8px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.75);
        color: #1f2937;
    }

    /* Main Content Panels */
    .panel-card {
        background: #f8fafc;
        border-radius: 20px;
        padding: 22px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        border: 1px solid #e5e7eb;
        margin-bottom: 16px;
    }
    .panel-heading {
        font-size: 18px;
        font-weight: 700;
        color: #111827;
        margin-bottom: 12px;
    }

    /* Text Area */
    textarea {
        background-color: #ffffff !important;
        color: #111827 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 14px !important;
        font-size: 15px !important;
    }

    /* Primary Action Button */
    .stButton > button {
        width: 100%;
        height: 48px;
        font-size: 16px;
        font-weight: 600;
        border-radius: 12px;
        background: linear-gradient(90deg, #3b82f6, #6366f1);
        color: #ffffff;
        border: none;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.25);
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #2563eb, #4f46e5);
        color: #ffffff;
    }

    /* Insight Rows */
    .insight-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #e5e7eb;
        font-size: 14px;
    }
    .insight-row:last-child {
        border-bottom: none;
    }
    .pill-tag {
        background: #e0e7ff;
        color: #3730a3;
        font-weight: 600;
        font-size: 12px;
        padding: 3px 10px;
        border-radius: 999px;
    }

    /* Footer */
    .footer-note {
        text-align: right;
        color: #6b7280;
        font-size: 12px;
        margin-top: 12px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -------------------------------------------------
# NLTK & DATA HELPERS
# -------------------------------------------------
@st.cache_resource
def get_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


stop_words = get_stopwords()


def clean_text(text):
    cleaned = re.sub("[^a-zA-Z]", " ", str(text).lower())
    words = [w for w in cleaned.split() if w not in stop_words]
    return " ".join(words)


@st.cache_data
def load_data(csv_path="dataset.csv", sample_size=5000):
    df = pd.read_csv(csv_path)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    df = df.dropna(subset=["text_", "label"]).copy()
    df["clean_review"] = df["text_"].apply(clean_text)
    return df


@st.cache_resource
def train_model(df):
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    x_vec = vectorizer.fit_transform(df["clean_review"])
    y = df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x_vec, y, test_size=0.2, random_state=42
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train, y_train)

    preds = clf.predict(x_test)
    acc = accuracy_score(y_test, preds)
    return vectorizer, clf, acc


# -------------------------------------------------
# LOAD & TRAIN
# -------------------------------------------------
try:
    data = load_data("dataset.csv", sample_size=5000)
    vectorizer, model, model_acc = train_model(data)
except FileNotFoundError:
    st.error("`dataset.csv` nahi mili. Kripya `dataset.csv` ko `app.py` ke saath rakhein.")
    st.stop()

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown('<div class="dash-title">Good Evening, Aditya</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dash-sub">Review authenticity analytics & real-time fake review detector</div>',
    unsafe_allow_html=True,
)

# -------------------------------------------------
# TOP KPI CARDS (3 COLUMNS)
# -------------------------------------------------
k1, k2, k3 = st.columns(3)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card kpi-purple">
            <div class="kpi-top"><span>Model Accuracy</span><span>🎯</span></div>
            <div class="kpi-num">{model_acc * 100:.1f}%</div>
            <div class="kpi-badge">TF-IDF + Logistic Regression</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card kpi-blue">
            <div class="kpi-top"><span>Trained Reviews</span><span>📊</span></div>
            <div class="kpi-num">{len(data):,}</div>
            <div class="kpi-badge">Cleaned NLP Corpus</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        """
        <div class="kpi-card kpi-pink">
            <div class="kpi-top"><span>Fake Threshold</span><span>⚡</span></div>
            <div class="kpi-num">60%</div>
            <div class="kpi-badge">Live Probability Scoring</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------------------------
# MAIN WORKSPACE: LEFT (ANALYZER + GRAPH) | RIGHT (INSIGHTS + DATASET GRAPH)
# -------------------------------------------------
left_col, right_col = st.columns([1.85, 1.15], gap="large")

with left_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-heading">Paste Review for Analysis</div>', unsafe_allow_html=True)

    review = st.text_area(
        "Review input",
        height=145,
        placeholder="Paste Amazon, Flipkart, or Google review here...",
        label_visibility="collapsed",
    )

    analyze_clicked = st.button("Analyze Review")

    if analyze_clicked:
        if not review.strip():
            st.warning("Pehle koi review text paste ya type karein.")
        else:
            with st.spinner("Analyzing review..."):
                time.sleep(0.4)

            cleaned = clean_text(review)
            vec = vectorizer.transform([cleaned])
            probs = model.predict_proba(vec)[0]
            genuine_prob = float(probs[0])
            fake_prob = float(probs[1])

            st.progress(min(max(fake_prob, 0.0), 1.0))

            if fake_prob >= 0.60:
                st.error(f"Fake Review Detected — Fake Probability: {fake_prob * 100:.1f}%")
            else:
                st.success(f"Genuine Review — Genuine Probability: {genuine_prob * 100:.1f}%")

            # Probability Bar Graph
            st.markdown("**Prediction Probability Breakdown**")
            fig_prob, ax_prob = plt.subplots(figsize=(6.2, 2.6))
            categories = ["Genuine Review", "Fake Review"]
            values = [genuine_prob * 100, fake_prob * 100]
            colors = ["#22c55e", "#ef4444"]

            bars = ax_prob.barh(categories, values, color=colors, height=0.5)
            ax_prob.set_xlim(0, 100)
            ax_prob.set_xlabel("Confidence (%)")
            ax_prob.spines["top"].set_visible(False)
            ax_prob.spines["right"].set_visible(False)
            fig_prob.patch.set_alpha(0.0)
            ax_prob.set_facecolor("none")

            for bar, val in zip(bars, values):
                ax_prob.text(
                    min(val + 2, 92),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="#111827",
                )

            plt.tight_layout()
            st.pyplot(fig_prob)
            plt.close(fig_prob)

    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    # Pipeline & Model Specs Card
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-heading">System Pipeline</div>', unsafe_allow_html=True)

    specs = [
        ("Vectorizer", "TF-IDF (1–2 grams)"),
        ("Max Features", "2,000 tokens"),
        ("Classifier", "Logistic Regression"),
        ("Decision Rule", "Fake >= 0.60"),
    ]
    for name, tag in specs:
        st.markdown(
            f'<div class="insight-row"><span>{name}</span><span class="pill-tag">{tag}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Dataset Class Distribution Graph
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-heading">Training Data Balance</div>', unsafe_allow_html=True)

    label_counts = data["label"].value_counts()
    genuine_count = int(label_counts.get(0, 0))
    fake_count = int(label_counts.get(1, 0))

    fig_dist, ax_dist = plt.subplots(figsize=(5.2, 2.8))
    dist_labels = ["Genuine (0)", "Fake (1)"]
    dist_vals = [genuine_count, fake_count]
    dist_cols = ["#6366f1", "#ec4899"]

    bars_d = ax_dist.bar(dist_labels, dist_vals, color=dist_cols, width=0.45)
    ax_dist.set_ylabel("Review Count")
    ax_dist.spines["top"].set_visible(False)
    ax_dist.spines["right"].set_visible(False)
    fig_dist.patch.set_alpha(0.0)
    ax_dist.set_facecolor("none")

    for bar, cnt in zip(bars_d, dist_vals):
        ax_dist.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(dist_vals) * 0.02,
            f"{cnt:,}",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#111827",
        )

    plt.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown(
    '<div class="footer-note">Developed by Aditya Kumar Gupta</div>',
    unsafe_allow_html=True,
)
