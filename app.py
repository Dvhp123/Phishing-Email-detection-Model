"""
app.py - Phishing Email Detection Model
Streamlit web dashboard for real-time email classification.
"""

import os
import sys
import re
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.feature_extraction import (
    extract_url_features, extract_text_features,
    extract_sender_features, EmailFeaturePipeline,
)

# ─────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "models", "phishing_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "models", "training_results.json")
PLOTS_DIR    = os.path.join(BASE_DIR, "models", "plots")

# ─────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0d1117;
    color: #e6edf3;
}

[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}

.main-header {
    background: linear-gradient(135deg, #1f2937 0%, #111827 50%, #0d1117 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 40%, rgba(88,166,255,0.08) 0%, transparent 60%);
}
.main-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #a371f7, #3fb950);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.main-header p {
    color: #8b949e;
    font-size: 1.05rem;
    margin: 8px 0 0 0;
}

.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: #58a6ff;
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: #58a6ff;
}
.metric-label {
    font-size: 0.85rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 4px;
}

.result-phishing {
    background: linear-gradient(135deg, #2d1b1b, #1a0f0f);
    border: 2px solid #f85149;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    animation: pulse-red 2s infinite;
}
.result-safe {
    background: linear-gradient(135deg, #1b2d1b, #0f1a0f);
    border: 2px solid #3fb950;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(248,81,73,0.3); }
    50% { box-shadow: 0 0 24px 6px rgba(248,81,73,0.15); }
}
@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 0 0 rgba(63,185,80,0.3); }
    50% { box-shadow: 0 0 24px 6px rgba(63,185,80,0.15); }
}
.result-verdict {
    font-size: 2rem;
    font-weight: 800;
    margin: 8px 0;
}
.result-confidence {
    font-size: 1rem;
    color: #8b949e;
    margin-top: 6px;
}

.feature-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
}
.badge-danger  { background: rgba(248,81,73,0.18); border: 1px solid #f85149; color: #f85149; }
.badge-safe    { background: rgba(63,185,80,0.18);  border: 1px solid #3fb950; color: #3fb950; }
.badge-neutral { background: rgba(88,166,255,0.15); border: 1px solid #58a6ff; color: #58a6ff; }

.section-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #e6edf3;
    border-bottom: 2px solid #30363d;
    padding-bottom: 10px;
    margin-bottom: 18px;
}

.stButton > button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2ea043, #3fb950) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(46,160,67,0.3) !important;
}

textarea, input {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 8px !important;
}
textarea:focus, input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.15) !important;
}

.info-box {
    background: rgba(88,166,255,0.08);
    border: 1px solid #58a6ff;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.9rem;
    color: #cdd9e5;
    margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["pipeline"]


@st.cache_data
def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    with open(RESULTS_PATH) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────
# Helper: Classify a single email
# ─────────────────────────────────────────────────────────────────────
def classify_email(model, pipeline, sender, subject, body, url=""):
    row = pd.DataFrame([{
        "sender": sender, "subject": subject, "body": body, "url": url
    }])
    X = pipeline.transform(row)
    pred   = model.predict(X)[0]
    prob   = model.predict_proba(X)[0]
    return pred, prob


def get_feature_breakdown(sender, subject, body, url):
    url_f    = extract_url_features(url)
    text_f   = extract_text_features(subject, body)
    sender_f = extract_sender_features(sender)
    return {**url_f, **text_f, **sender_f}


# ─────────────────────────────────────────────────────────────────────
# Plot helpers (inline, dark theme)
# ─────────────────────────────────────────────────────────────────────
BG    = "#0d1117"
CARD  = "#161b22"

def make_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Safe","Phishing"],
                yticklabels=["Safe","Phishing"],
                linewidths=1, linecolor="#30363d",
                annot_kws={"size":16,"weight":"bold","color":"#e6edf3"},
                ax=ax)
    ax.set_xlabel("Predicted", fontsize=11, color="#e6edf3")
    ax.set_ylabel("Actual", fontsize=11, color="#e6edf3")
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold", color="#e6edf3", pad=12)
    ax.tick_params(colors="#e6edf3")
    plt.tight_layout()
    return fig


def make_roc_curve(y_test, y_prob):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    ax.plot(fpr, tpr, color="#58a6ff", lw=2.5,
            label=f"AUC = {roc_auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#58a6ff")
    ax.plot([0,1],[0,1],"--", color="#30363d", lw=1.5)
    ax.set_xlabel("False Positive Rate", fontsize=11, color="#e6edf3")
    ax.set_ylabel("True Positive Rate", fontsize=11, color="#e6edf3")
    ax.set_title("ROC Curve", fontsize=13, fontweight="bold", color="#e6edf3", pad=12)
    ax.legend(fontsize=10, facecolor=CARD, edgecolor="#30363d", labelcolor="#e6edf3")
    ax.tick_params(colors="#e6edf3")
    ax.grid(color="#21262d", linestyle="--", alpha=0.5)
    ax.set_facecolor(CARD)
    plt.tight_layout()
    return fig


def make_model_bar(results):
    models  = list(results.keys())
    metrics = ["accuracy","precision","recall","f1","auc"]
    colors  = ["#58a6ff","#3fb950","#d29922","#f85149","#a371f7"]
    x = np.arange(len(models))
    w = 0.14
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    for i,(m,c) in enumerate(zip(metrics,colors)):
        vals = [results[mdl][m] for mdl in models]
        ax.bar(x + i*w, vals, w, label=m.capitalize(), color=c, alpha=0.88, edgecolor="#30363d")
    ax.set_xticks(x + w*2)
    ax.set_xticklabels(models, fontsize=9, color="#e6edf3", rotation=15, ha="right")
    ax.set_ylim(0,1.12)
    ax.set_ylabel("Score", fontsize=11, color="#e6edf3")
    ax.set_title("Model Comparison", fontsize=13, fontweight="bold", color="#e6edf3", pad=12)
    ax.legend(fontsize=9, facecolor=CARD, edgecolor="#30363d", labelcolor="#e6edf3")
    ax.tick_params(colors="#e6edf3")
    ax.grid(axis="y", color="#21262d", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────
def main():
    model, pipeline = load_model()
    results_data    = load_results()

    # ── Sidebar ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 16px 0 8px 0;'>
            <span style='font-size:3rem;'>🛡️</span>
            <h2 style='color:#58a6ff; margin:8px 0 4px 0; font-size:1.2rem;'>PhishGuard AI</h2>
            <p style='color:#8b949e; font-size:0.82rem;'>Powered by Scikit-learn</p>
        </div>
        <hr style='border-color:#30363d;'>
        """, unsafe_allow_html=True)

        page = st.radio("Navigation", ["🔍 Classify Email", "📊 Model Performance", "ℹ️ About"],
                         label_visibility="collapsed")

        if results_data:
            best = results_data["best_model"]
            acc  = results_data["results"][best]["accuracy"]
            st.markdown(f"""
            <div style='background:#161b22; border:1px solid #30363d; border-radius:10px;
                        padding:14px; margin-top:20px;'>
                <div style='color:#8b949e; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.05em;'>Best Model</div>
                <div style='color:#e6edf3; font-weight:700; margin:4px 0;'>{best}</div>
                <div style='color:#3fb950; font-size:1.4rem; font-weight:800;'>{acc:.2%}</div>
                <div style='color:#8b949e; font-size:0.78rem;'>Accuracy</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style='position:absolute; bottom:20px; left:0; right:0; text-align:center;
                    color:#484f58; font-size:0.75rem;'>
            Cybersecurity ML Project
        </div>
        """, unsafe_allow_html=True)

    # ── Header ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ Phishing Email Detection Model</h1>
        <p>Advanced machine learning system using Scikit-learn to identify phishing attacks in real-time</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("⚠️ **Model not found!** Please run the training pipeline first:")
        st.code("""
# Step 1: Generate dataset
python data/generate_dataset.py

# Step 2: Train the model
python src/train_model.py

# Step 3: Generate evaluation plots
python src/evaluate_model.py
        """, language="bash")
        return

    # ═══════════════════════════════════════════════════════════════
    # PAGE 1 - CLASSIFY EMAIL
    # ═══════════════════════════════════════════════════════════════
    if "Classify" in page:
        col_left, col_right = st.columns([1.1, 0.9], gap="large")

        with col_left:
            st.markdown('<div class="section-title">📧 Email Input</div>', unsafe_allow_html=True)

            # Sample emails
            st.markdown("**Quick load a sample email:**")
            sample_col1, sample_col2 = st.columns(2)
            with sample_col1:
                if st.button("🎣 Load Phishing Sample"):
                    st.session_state["sample_sender"]  = "security@paypa1-secure.xyz"
                    st.session_state["sample_subject"] = "URGENT: Your account has been suspended!"
                    st.session_state["sample_body"]    = """Dear Customer,

We have detected suspicious activity on your account. Your account will be SUSPENDED
unless you verify your identity within 24 hours.

Click here immediately: http://192.168.10.5/verify-account.php?id=839281
Or visit: http://paypa1-secure-login.xyz/verify

Failure to respond will result in PERMANENT closure of your account.

Regards,
Security Team"""
                    st.session_state["sample_url"] = "http://paypa1-secure-login.xyz/verify"

            with sample_col2:
                if st.button("✅ Load Safe Sample"):
                    st.session_state["sample_sender"]  = "noreply@github.com"
                    st.session_state["sample_subject"] = "Your pull request was merged"
                    st.session_state["sample_body"]    = """Hi there,

Your GitHub pull request #247 'Fix authentication bug' has been successfully merged into main.

Repository: myorg/myproject
Merged by: jane.doe
View changes: https://github.com/myorg/myproject/pull/247

Thanks for your contribution!
GitHub"""
                    st.session_state["sample_url"] = "https://github.com/myorg/myproject/pull/247"

            sender  = st.text_input("Sender Email",
                value=st.session_state.get("sample_sender", ""),
                placeholder="e.g., noreply@bank.com")
            subject = st.text_input("Email Subject",
                value=st.session_state.get("sample_subject", ""),
                placeholder="e.g., Action Required: Verify your account")
            body    = st.text_area("Email Body",
                value=st.session_state.get("sample_body", ""),
                height=220,
                placeholder="Paste the email body text here...")
            url     = st.text_input("Primary URL (optional)",
                value=st.session_state.get("sample_url", ""),
                placeholder="e.g., http://suspicious-link.xyz/verify")

            analyze_btn = st.button("🔍 Analyze Email")

        with col_right:
            st.markdown('<div class="section-title">🎯 Detection Result</div>', unsafe_allow_html=True)

            if analyze_btn and (subject or body):
                with st.spinner("Analyzing email..."):
                    pred, prob = classify_email(model, pipeline, sender, subject, body, url)
                    features   = get_feature_breakdown(sender, subject, body, url)

                is_phishing = pred == 1
                conf_phish  = prob[1] * 100
                conf_safe   = prob[0] * 100

                if is_phishing:
                    st.markdown(f"""
                    <div class="result-phishing">
                        <div style='font-size:3rem;'>⚠️</div>
                        <div class="result-verdict" style='color:#f85149;'>PHISHING DETECTED</div>
                        <div class="result-confidence">Phishing confidence: <strong style='color:#f85149'>{conf_phish:.1f}%</strong></div>
                        <div style='color:#8b949e; font-size:0.85rem; margin-top:8px;'>
                            This email shows signs of a phishing attack. Do NOT click any links or provide credentials.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-safe">
                        <div style='font-size:3rem;'>✅</div>
                        <div class="result-verdict" style='color:#3fb950;'>SAFE EMAIL</div>
                        <div class="result-confidence">Safe confidence: <strong style='color:#3fb950'>{conf_safe:.1f}%</strong></div>
                        <div style='color:#8b949e; font-size:0.85rem; margin-top:8px;'>
                            This email appears to be legitimate based on our analysis.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Confidence bar
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Confidence Breakdown**")
                col_p, col_s = st.columns(2)
                with col_p:
                    st.metric("🎣 Phishing", f"{conf_phish:.1f}%",
                              delta=None,
                              help="Probability this is a phishing email")
                with col_s:
                    st.metric("✅ Safe", f"{conf_safe:.1f}%",
                              delta=None,
                              help="Probability this is a legitimate email")

                # Feature badges
                st.markdown("<br>**Detected Risk Signals:**", unsafe_allow_html=True)
                badges_html = ""
                risk_map = {
                    "urgent_word_count":       ("🔴 Urgent Keywords", "danger",  lambda v: v > 0),
                    "has_suspicious_tld":      ("🔴 Suspicious TLD", "danger",   lambda v: v == 1),
                    "has_ip":                  ("🔴 IP in URL",       "danger",   lambda v: v == 1),
                    "has_ip_in_body":          ("🔴 IP URL in Body",  "danger",   lambda v: v == 1),
                    "has_click_here":          ("🟠 'Click Here'",    "danger",   lambda v: v == 1),
                    "exclamation_count":       ("🟠 Exclamation (!)", "danger",   lambda v: v > 2),
                    "has_https":               ("🟢 HTTPS",           "safe",     lambda v: v == 1),
                    "sender_is_trusted":       ("🟢 Trusted Sender",  "safe",     lambda v: v == 1),
                    "sender_has_suspicious_tld":("🔴 Suspicious Sender","danger", lambda v: v == 1),
                    "has_dollar":              ("🟠 Money Mentioned", "neutral",  lambda v: v == 1),
                    "num_urls_in_body":        ("🔗 URLs in Body",    "neutral",  lambda v: v > 0),
                }
                for key, (label, cls, check) in risk_map.items():
                    if key in features and check(features[key]):
                        badges_html += f'<span class="feature-badge badge-{cls}">{label}</span>'

                if badges_html:
                    st.markdown(badges_html, unsafe_allow_html=True)
                else:
                    st.markdown('<span class="feature-badge badge-safe">✅ No risk signals found</span>',
                                unsafe_allow_html=True)

                # Raw feature table (expandable)
                with st.expander("📋 Raw Feature Values"):
                    feat_df = pd.DataFrame(features.items(), columns=["Feature", "Value"])
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)

            elif analyze_btn:
                st.warning("⚠️ Please enter at least an email subject or body to analyze.")
            else:
                st.markdown("""
                <div class="info-box">
                    👈 <strong>Enter an email</strong> on the left and click <strong>Analyze Email</strong>
                    to get an instant phishing/safe classification with detailed risk signals.
                    <br><br>
                    Use the <strong>Quick Load</strong> buttons to try sample emails.
                </div>
                """, unsafe_allow_html=True)

                # How it works cards
                st.markdown("**How It Works:**")
                how_cols = st.columns(3)
                icons  = ["📝", "⚙️", "🎯"]
                titles = ["Text Analysis", "URL Inspection", "ML Classification"]
                descs  = [
                    "Scans for urgent words, keywords, and suspicious patterns",
                    "Checks IPs, suspicious TLDs, redirects & entropy",
                    "Random Forest + TF-IDF gives a confidence score",
                ]
                for col, icon, title, desc in zip(how_cols, icons, titles, descs):
                    with col:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div style='font-size:2rem;'>{icon}</div>
                            <div style='font-weight:700; color:#e6edf3; margin:8px 0 4px 0;'>{title}</div>
                            <div style='font-size:0.82rem; color:#8b949e;'>{desc}</div>
                        </div>
                        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # PAGE 2 - MODEL PERFORMANCE
    # ═══════════════════════════════════════════════════════════════
    elif "Performance" in page:
        st.markdown('<div class="section-title">📊 Model Performance Dashboard</div>',
                    unsafe_allow_html=True)

        if results_data is None:
            st.error("Training results not found. Please run `src/train_model.py` first.")
            return

        res     = results_data["results"]
        best_nm = results_data["best_model"]
        best_r  = res[best_nm]
        y_test  = np.array(results_data["y_test"])
        y_pred  = np.array(results_data["y_pred"])
        y_prob  = np.array(results_data["y_prob"])

        # KPI row
        kpis = [
            ("🎯 Accuracy",  f"{best_r['accuracy']:.2%}"),
            ("🔍 Precision", f"{best_r['precision']:.2%}"),
            ("📡 Recall",    f"{best_r['recall']:.2%}"),
            ("⚖️ F1-Score",  f"{best_r['f1']:.2%}"),
            ("📈 AUC-ROC",   f"{best_r['auc']:.4f}"),
        ]
        kpi_cols = st.columns(len(kpis))
        for col, (label, val) in zip(kpi_cols, kpis):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-box" style='margin-top:20px;'>
            🏆 <strong>Best Model:</strong> {best_nm} &nbsp;|&nbsp;
            Dataset: 4,000 emails (2,000 phishing + 2,000 safe) &nbsp;|&nbsp;
            Train/Test split: 80/20
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        plot_col1, plot_col2 = st.columns(2)
        with plot_col1:
            st.markdown("**Confusion Matrix**")
            st.pyplot(make_confusion_matrix(y_test, y_pred), use_container_width=True)
        with plot_col2:
            st.markdown("**ROC Curve**")
            st.pyplot(make_roc_curve(y_test, y_prob), use_container_width=True)

        st.markdown("<br>**All Models Comparison**", unsafe_allow_html=True)
        st.pyplot(make_model_bar(res), use_container_width=True)

        # Detailed table
        st.markdown("<br>**Detailed Metrics Table**", unsafe_allow_html=True)
        table_df = pd.DataFrame(res).T.reset_index().rename(columns={"index": "Model"})
        for c in ["accuracy","precision","recall","f1","auc"]:
            table_df[c] = table_df[c].apply(lambda v: f"{v:.4f}")
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════════
    # PAGE 3 - ABOUT
    # ═══════════════════════════════════════════════════════════════
    else:
        st.markdown('<div class="section-title">ℹ️ About This Project</div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("""
            ### 🛡️ Phishing Email Detection Model

            A cybersecurity machine learning project built using **Scikit-learn**
            to classify emails as **Phishing** or **Safe** with high accuracy.

            #### 🔬 Feature Engineering
            - **URL Features**: IP detection, suspicious TLDs, HTTPS, redirects, Shannon entropy
            - **Text Features**: Urgency keywords, exclamation count, capital ratio, dollar signs
            - **Sender Features**: Domain trustworthiness, TLD analysis
            - **TF-IDF**: Bigram text vectorization (300 features)

            #### 🤖 Models Trained
            | Model | Description |
            |-------|-------------|
            | Random Forest | Ensemble of 200 decision trees |
            | Logistic Regression | Linear classifier with L2 regularization |
            | Gradient Boosting | Sequential boosting ensemble |
            | Complement Naive Bayes | Probabilistic text classifier |
            """)

        with col_b:
            st.markdown("""
            #### 📁 Project Structure
            ```
            Phishing Email Detection Model/
            ├── data/
            │   ├── generate_dataset.py
            │   └── phishing_emails.csv
            ├── models/
            │   ├── phishing_model.pkl
            │   └── plots/
            ├── src/
            │   ├── feature_extraction.py
            │   ├── train_model.py
            │   └── evaluate_model.py
            ├── app.py
            └── requirements.txt
            ```

            #### 🚀 Getting Started
            ```bash
            # Install dependencies
            pip install -r requirements.txt

            # Generate dataset
            python data/generate_dataset.py

            # Train model
            python src/train_model.py

            # Generate plots
            python src/evaluate_model.py

            # Launch dashboard
            streamlit run app.py
            ```
            """)

        st.markdown("""
        <div class="info-box" style='margin-top:16px;'>
            💡 <strong>Key Insight:</strong> Phishing emails commonly use urgency tactics, suspicious URLs 
            (IP addresses, uncommon TLDs like .xyz, .tk, .ru), and manipulation keywords like "verify", 
            "suspended", "winner", and "claim". Our ML model learns these patterns automatically from 
            labeled training data and achieves >95% accuracy.
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
