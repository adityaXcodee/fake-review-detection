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
from streamlit.errors import StreamlitSecretNotFoundError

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
# CLEAN DASHBOARD CSS (HIGH CONTRAST & NO TEXT CLASH)
# -------------------------------------------------
st.markdown(
    """
<style>
    /* Hide Streamlit internal header, menu, footer & toolbar */
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    [data-testid="stToolbar"] {visibility: hidden !important;}
    [data-testid="stHeader"] {display: none !important;}
    [data-testid="stDecoration"] {display: none !important;}

    .block-container {
        padding-top: 1.5rem !important;
    }

    .stApp {
        background: linear-gradient(145deg, #eef2f7 0%, #e4e9f2 100%);
        color: #0f172a;
    }

    /* Force dark readable text on labels, captions, markdown */
    .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown div,
    .stCaption, [data-testid="stCaptionContainer"],
    label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
    }

    .dash-title {
        font-size: 30px;
        font-weight: 800;
        color: #0f172a !important;
        margin-bottom: 2px;
    }
    .dash-sub {
        font-size: 14px;
        color: #475569 !important;
        margin-bottom: 18px;
    }

    /* Pastel KPI Cards */
    .kpi-card {
        border-radius: 20px;
        padding: 20px 22px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.8);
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
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 10px;
    }
    .kpi-num {
        font-size: 36px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }
    .kpi-badge {
        display: inline-block;
        margin-top: 8px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.85);
        color: #1e293b;
    }

    /* Style Streamlit Form as Clean Card */
    [data-testid="stForm"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 18px !important;
        padding: 20px !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06) !important;
    }

    /* Inputs & Textarea */
    .stTextInput input, .stTextArea textarea {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        border: 1.5px solid #94a3b8 !important;
        border-radius: 12px !important;
        font-size: 15px !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }

    /* All Buttons (Normal + Form Submit) */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        width: 100%;
        height: 46px;
        font-size: 15px;
        font-weight: 700;
        border-radius: 12px;
        background: linear-gradient(90deg, #2563eb, #4f46e5) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: none !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.25);
    }
    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #4338ca) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stButton > button p,
    [data-testid="stFormSubmitButton"] > button p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    /* Info Rows */
    .insight-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #e2e8f0;
        font-size: 14px;
        color: #0f172a;
    }
    .insight-row:last-child {
        border-bottom: none;
    }
    .pill-tag {
        background: #e0e7ff;
        color: #1e1b4b;
        font-weight: 700;
        font-size: 12px;
        padding: 4px 10px;
        border-radius: 999px;
    }

    .footer-note {
        text-align: right;
        color: #475569;
        font-size: 12px;
        margin-top: 16px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -------------------------------------------------
# AUTH HELPERS (SAFE WITHOUT SECRETS.TOML)
# -------------------------------------------------
def format_name_from_email(email: str) -> str:
    local_part = email.split("@")[0]
    cleaned = re.sub(r"[._-]+", " ", local_part)
    cleaned = re.sub(r"\d+", "", cleaned).strip()
    return cleaned.title() if cleaned else "User"


def has_native_oauth() -> bool:
    if not hasattr(st, "login"):
        return False
    try:
        return "auth" in st.secrets
    except StreamlitSecretNotFoundError:
        return False


def get_logged_in_user():
    if (
        has_native_oauth()
        and getattr(st, "user", None)
        and getattr(st.user, "is_logged_in", False)
    ):
        email = getattr(st.user, "email", "") or ""
        name = (
            getattr(st.user, "name", "")
            or (format_name_from_email(email) if email else "Google User")
        )
        return {"name": name, "email": email, "method": "Google OAuth"}

    return st.session_state.get("gmail_user")


def render_login_screen():
    _, mid, _ = st.columns([1, 1.35, 1])
    with mid:
        st.markdown("### Sign in with Gmail")
        st.caption(
            "Sign in with your Gmail account so your name appears on the dashboard."
        )

        if has_native_oauth():
            if st.button("Continue with Google"):
                st.login("google")

        with st.form("gmail_login_form", clear_on_submit=False):
            gmail_input = st.text_input("Gmail Address", placeholder="yourname@gmail.com")
            display_name_input = st.text_input(
                "Your Name (Optional)",
                placeholder="Auto-detected from Gmail if left blank",
            )
            submitted = st.form_submit_button("Login with Gmail")

            if submitted:
                email_clean = gmail_input.strip().lower()
                if not email_clean.endswith("@gmail.com") or len(email_clean.split("@")[0]) < 2:
                    st.error("Please enter a valid @gmail.com address.")
                else:
                    final_name = display_name_input.strip() or format_name_from_email(
                        email_clean
                    )
                    st.session_state["gmail_user"] = {
                        "name": final_name,
                        "email": email_clean,
                        "method": "Gmail Sign-In",
                    }
                    st.rerun()


current_user = get_logged_in_user()
if not current_user:
    render_login_screen()
    st.stop()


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


try:
    data = load_data("dataset.csv", sample_size=5000)
    vectorizer, model, model_acc = train_model(data)
except FileNotFoundError:
    st.error("`dataset.csv` not found. Please place `dataset.csv` alongside your app file.")
    st.stop()


# -------------------------------------------------
# HEADER WITH LOGGED-IN USER NAME & LOGOUT
# -------------------------------------------------
h_left, h_right = st.columns([4, 1])
with h_left:
    st.markdown(
        f'<div class="dash-title">Good Evening, {current_user["name"]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="dash-sub">Signed in as {current_user["email"]} • Fake review authenticity dashboard</div>',
        unsafe_allow_html=True,
    )
with h_right:
    st.write("")
    if st.button("Logout"):
        if (
            has_native_oauth()
            and getattr(st, "user", None)
            and getattr(st.user, "is_logged_in", False)
        ):
            st.logout()
        st.session_state.pop("gmail_user", None)
        st.rerun()


# -------------------------------------------------
# TOP KPI CARDS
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
    st.markdown("#### Paste Review for Analysis")

    review = st.text_area(
        "Review input",
        height=150,
        placeholder="Paste Amazon, Flipkart, or Google review here...",
        label_visibility="collapsed",
    )

    if st.button("Analyze Review"):
        if not review.strip():
            st.warning("Please enter or paste a review first.")
        else:
            with st.spinner("Analyzing review..."):
                time.sleep(0.3)

            cleaned = clean_text(review)
            vec = vectorizer.transform([cleaned])
            probs = model.predict_proba(vec)[0]
            genuine_prob = float(probs[0])
            fake_prob = float(probs[1])

            st.progress(min(max(fake_prob, 0.0), 1.0))

            if fake_prob >= 0.60:
                st.error(
                    f"Fake Review Detected — Fake Probability: {fake_prob * 100:.1f}%"
                )
            else:
                st.success(
                    f"Genuine Review — Genuine Probability: {genuine_prob * 100:.1f}%"
                )

            st.markdown("**Prediction Probability Breakdown**")
            fig_prob, ax_prob = plt.subplots(figsize=(6.2, 2.6))
            categories = ["Genuine Review", "Fake Review"]
            values = [genuine_prob * 100, fake_prob * 100]
            colors = ["#16a34a", "#dc2626"]

            bars = ax_prob.barh(categories, values, color=colors, height=0.5)
            ax_prob.set_xlim(0, 100)
            ax_prob.set_xlabel("Confidence (%)")
            ax_prob.spines["top"].set_visible(False)
            ax_prob.spines["right"].set_visible(False)
            fig_prob.patch.set_alpha(0.0)
            ax_prob.set_facecolor("none")

            for bar, val in zip(bars, values):
                ax_prob.text(
                    min(val + 2, 90),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="#0f172a",
                )

            plt.tight_layout()
            st.pyplot(fig_prob)
            plt.close(fig_prob)

with right_col:
    st.markdown("#### System Pipeline")

    specs = [
        ("Active User", current_user["name"]),
        ("Vectorizer", "TF-IDF (1–2 grams)"),
        ("Classifier", "Logistic Regression"),
        ("Decision Rule", "Fake >= 0.60"),
    ]
    for name, tag in specs:
        st.markdown(
            f'<div class="insight-row"><span>{name}</span><span class="pill-tag">{tag}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### Training Data Balance")

    label_counts = data["label"].value_counts()
    genuine_count = int(label_counts.get(0, 0))
    fake_count = int(label_counts.get(1, 0))

    fig_dist, ax_dist = plt.subplots(figsize=(5.2, 2.8))
    dist_labels = ["Genuine (0)", "Fake (1)"]
    dist_vals = [genuine_count, fake_count]
    dist_cols = ["#4f46e5", "#db2777"]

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
            color="#0f172a",
        )

    plt.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)

st.markdown(
    '<div class="footer-note">Fake Review Detection Dashboard</div>',
    unsafe_allow_html=True,
)
