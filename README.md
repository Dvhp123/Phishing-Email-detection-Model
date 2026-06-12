<<<<<<< HEAD
# 🛡️ Phishing Email Detection Model

A **machine learning cybersecurity project** built with Python and Scikit-learn to detect phishing emails with high accuracy.

## 🎯 Features

- **Multi-classifier training**: Random Forest, Logistic Regression, Gradient Boosting, Naive Bayes
- **Advanced feature engineering**: URL analysis, text features, TF-IDF, sender domain inspection
- **Interactive Streamlit dashboard**: Real-time email classification with risk badges
- **Visual evaluation**: Confusion matrix, ROC curve, model comparison charts

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python data/generate_dataset.py
```

### 3. Train the model
```bash
python src/train_model.py
```

### 4. Generate evaluation plots
```bash
python src/evaluate_model.py
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```

## 📁 Project Structure

```
Phishing Email Detection Model/
├── data/
│   ├── generate_dataset.py     # Synthetic email dataset generator (4000 samples)
│   └── phishing_emails.csv     # Generated labeled dataset
├── models/
│   ├── phishing_model.pkl      # Saved best trained model + pipeline
│   ├── training_results.json   # Metrics for all models
│   └── plots/                  # Evaluation plots (PNG)
├── src/
│   ├── feature_extraction.py   # URL + text + sender feature engineering
│   ├── train_model.py          # Training pipeline
│   └── evaluate_model.py       # Evaluation plots
├── app.py                      # Streamlit web dashboard
├── requirements.txt
└── README.md
```

## 🔬 Feature Engineering

| Category | Features |
|----------|----------|
| URL | IP detection, suspicious TLD, HTTPS, redirects, length, entropy |
| Text | Urgency keywords, exclamations, capital ratio, digits, dollar signs |
| Sender | Domain trust, suspicious TLD |
| TF-IDF | 300-feature bigram vectorization |

## 📊 Expected Results

| Model | Accuracy | F1 |
|-------|----------|----|
| Random Forest | ~97% | ~0.97 |
| Gradient Boosting | ~96% | ~0.96 |
| Logistic Regression | ~92% | ~0.92 |
| Complement Naive Bayes | ~88% | ~0.88 |

## 🛡️ Phishing Indicators Detected

- IP addresses in URLs (e.g., `http://192.168.1.1/login`)
- Suspicious TLDs (`.xyz`, `.tk`, `.ru`, `.ml`, `.ga`)
- Urgency keywords: *urgent, verify, suspended, claim, winner*
- Excessive exclamation marks
- HTTP vs HTTPS
- High URL entropy (obfuscated links)

---
*Cybersecurity ML Project — Built with Python, Scikit-learn & Streamlit*
=======
# Phishing-Email-detection-Model
A Phishing Detection Model is a machine learning or AI-based system that identifies and detects phishing websites, emails, or messages designed to steal sensitive information such as usernames, passwords, banking details, and personal data.
>>>>>>> 39fee175bc771e168fad33efcc5b0c9a975d0b2e
