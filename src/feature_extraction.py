"""
feature_extraction.py
Extracts text-based and URL-based features from email data.
"""

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp


# ─────────────────────────────────────────────
# Phishing keyword lists
# ─────────────────────────────────────────────
URGENT_WORDS = [
    "urgent", "immediately", "action required", "expire", "suspended",
    "verify", "confirm", "click here", "limited time", "act now",
    "final notice", "account closed", "winner", "congratulations",
    "free", "gift", "prize", "won", "selected", "claim", "reward",
    "password", "credentials", "ssn", "social security", "bank",
    "billing", "payment", "invoice overdue", "warning", "alert",
]

SUSPICIOUS_TLDS = [".xyz", ".tk", ".ru", ".ml", ".ga", ".cf", ".gq", ".pw",
                   ".info", ".phish", ".net", ".biz"]

TRUSTED_DOMAINS = [
    "google.com", "github.com", "amazon.com", "fedex.com", "linkedin.com",
    "microsoft.com", "apple.com", "paypal.com", "netflix.com", "aws.amazon.com",
]


# ─────────────────────────────────────────────
# URL Feature Extraction
# ─────────────────────────────────────────────
def extract_url_features(url: str) -> dict:
    """Extract security-relevant features from a URL string."""
    if not isinstance(url, str) or url.strip() == "":
        return {
            "has_url": 0, "url_length": 0, "num_dots": 0,
            "has_ip": 0, "has_https": 0, "has_suspicious_tld": 0,
            "has_at_symbol": 0, "num_hyphens": 0, "subdomain_count": 0,
            "has_redirect": 0, "url_entropy": 0.0,
        }

    has_ip = 1 if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", url) else 0
    has_https = 1 if url.lower().startswith("https://") else 0
    has_at = 1 if "@" in url else 0
    has_redirect = 1 if ("redirect" in url.lower() or "url=" in url.lower()) else 0

    suspicious_tld = any(url.lower().endswith(t) or t + "/" in url.lower()
                         for t in SUSPICIOUS_TLDS)

    try:
        domain_part = re.sub(r"https?://", "", url).split("/")[0]
        subdomain_count = max(0, len(domain_part.split(".")) - 2)
        num_dots = url.count(".")
        num_hyphens = url.count("-")
    except Exception:
        domain_part, subdomain_count, num_dots, num_hyphens = "", 0, 0, 0

    # Shannon entropy of the URL
    url_clean = re.sub(r"https?://", "", url)
    if url_clean:
        prob = [float(url_clean.count(c)) / len(url_clean) for c in set(url_clean)]
        entropy = -sum(p * np.log2(p) for p in prob if p > 0)
    else:
        entropy = 0.0

    return {
        "has_url": 1,
        "url_length": len(url),
        "num_dots": num_dots,
        "has_ip": has_ip,
        "has_https": has_https,
        "has_suspicious_tld": int(suspicious_tld),
        "has_at_symbol": has_at,
        "num_hyphens": num_hyphens,
        "subdomain_count": subdomain_count,
        "has_redirect": has_redirect,
        "url_entropy": round(entropy, 4),
    }


# ─────────────────────────────────────────────
# Text / Body Feature Extraction
# ─────────────────────────────────────────────
def extract_text_features(subject: str, body: str) -> dict:
    """Extract hand-crafted features from email text."""
    text = f"{subject} {body}".lower()
    full_text = f"{subject} {body}"

    urgent_count = sum(1 for w in URGENT_WORDS if w in text)
    exclamation_count = full_text.count("!")
    question_count = full_text.count("?")

    words = full_text.split()
    total_words = len(words) if words else 1
    capital_words = sum(1 for w in words if w.isupper() and len(w) > 1)
    capital_ratio = capital_words / total_words

    digit_count = sum(c.isdigit() for c in full_text)
    has_dollar = 1 if "$" in full_text else 0
    has_percentage = 1 if "%" in full_text else 0

    # Count URLs in body
    urls_in_body = re.findall(r"https?://\S+", full_text)
    num_urls_body = len(urls_in_body)

    # Check suspicious patterns
    has_ip_in_body = 1 if re.search(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text) else 0
    has_click_here = 1 if ("click here" in text or "click the link" in text) else 0

    subject_upper_ratio = (
        sum(1 for c in subject if c.isupper()) / len(subject) if subject else 0
    )

    return {
        "urgent_word_count": urgent_count,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "capital_ratio": round(capital_ratio, 4),
        "subject_upper_ratio": round(subject_upper_ratio, 4),
        "digit_count": digit_count,
        "has_dollar": has_dollar,
        "has_percentage": has_percentage,
        "num_urls_in_body": num_urls_body,
        "has_ip_in_body": has_ip_in_body,
        "has_click_here": has_click_here,
        "word_count": total_words,
    }


# ─────────────────────────────────────────────
# Sender Feature Extraction
# ─────────────────────────────────────────────
def extract_sender_features(sender: str) -> dict:
    """Extract features from the sender email address."""
    if not isinstance(sender, str):
        return {"sender_has_suspicious_tld": 0, "sender_is_trusted": 0, "sender_domain_length": 0}

    domain = sender.split("@")[-1].lower() if "@" in sender else sender.lower()
    suspicious_tld = any(domain.endswith(t.lstrip(".")) for t in SUSPICIOUS_TLDS)
    is_trusted = any(td in domain for td in TRUSTED_DOMAINS)

    return {
        "sender_has_suspicious_tld": int(suspicious_tld),
        "sender_is_trusted": int(is_trusted),
        "sender_domain_length": len(domain),
    }


# ─────────────────────────────────────────────
# Full Feature Pipeline
# ─────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame with columns [sender, subject, body, url],
    returns a DataFrame of all hand-crafted features.
    """
    url_feats = df["url"].fillna("").apply(extract_url_features).apply(pd.Series)
    text_feats = df.apply(
        lambda r: extract_text_features(str(r["subject"]), str(r["body"])), axis=1
    ).apply(pd.Series)
    sender_feats = df["sender"].fillna("").apply(extract_sender_features).apply(pd.Series)

    return pd.concat([url_feats, text_feats, sender_feats], axis=1)


class EmailFeaturePipeline:
    """
    Combines hand-crafted features with TF-IDF features.
    fit_transform / transform interface for sklearn compatibility.
    """

    def __init__(self, max_tfidf_features: int = 300):
        self.tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._fitted = False

    def _get_text(self, df: pd.DataFrame) -> list:
        return (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        hand = build_features(df).values.astype(np.float32)
        tfidf_mat = self.tfidf.fit_transform(self._get_text(df))
        self._fitted = True
        return sp.hstack([sp.csr_matrix(hand), tfidf_mat])

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted. Call fit_transform first.")
        hand = build_features(df).values.astype(np.float32)
        tfidf_mat = self.tfidf.transform(self._get_text(df))
        return sp.hstack([sp.csr_matrix(hand), tfidf_mat])

    def get_feature_names(self) -> list:
        hand_names = list(build_features(
            pd.DataFrame([{"sender": "", "subject": "", "body": "", "url": ""}])
        ).columns)
        return hand_names + list(self.tfidf.get_feature_names_out())
