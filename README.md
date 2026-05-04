# ThreatSense UBA — Insider Threat Detection System

A Streamlit web application that deploys a trained AdaBoost classifier to detect insider threats in university information systems using User Behaviour Analytics (UBA).

## Project Overview

This app is based on a master's research study collecting survey data from 151 respondents across:
- Lagos State University (LASU)
- University of Lagos (UNILAG)  
- Miva Open University

**Best model deployed:** AdaBoost (F1 = 0.50, Recall = 75% on high-risk class)

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## Project Structure

```
threat_app/
├── app.py            ← Main Streamlit application
├── model.pkl         ← Trained AdaBoost model (scikit-learn Pipeline)
├── requirements.txt  ← Python dependencies
└── README.md
```

---

## How the Model Was Built

1. **Data:** 151-row survey dataset with 27 columns
2. **Feature engineering:** 10 binary UBA risk flags derived from responses
3. **Risk scoring:** Low (0–2), Medium (3–4), High (≥5)
4. **Target variable:** `target_high_risk` (1 if High risk, else 0)
5. **Training:** 75/25 stratified split, `random_state=42`
6. **Model:** `AdaBoostClassifier` wrapped in a `sklearn.Pipeline` with `OneHotEncoder`

### UBA Risk Flags (10 features)
| Flag | Condition |
|------|-----------|
| Off-campus access | Off Campus == Yes |
| Outside official hours | Access Time contains 'outside' |
| Shared/public device | Device contains 'shared' |
| Poor password hygiene | Password Change in [Rarely, Never] |
| Shared login credentials | Shared Login in [Occasionally, Frequently] |
| Used another's login | Used Others Login == Yes |
| Accessed unrelated info | Unrelated Info == Yes |
| Stayed logged in | Stay Logged In == Yes |
| Large data transfer | Large Data Transfer == Yes |
| Bypassed restrictions | Bypass Restrictions == Yes |

---

## Deploy to Streamlit Cloud (Free)

1. Push this folder to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Deploy — your app will be live at a public URL

---

## Model Performance Summary

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| **AdaBoost** ✅ | 84.2% | 37.5% | **75.0%** | **50.0%** |
| Logistic Regression | 78.9% | 30.0% | 75.0% | 42.9% |
| Random Forest | 86.8% | 0% | 0% | 0% |
| Gradient Boosting | 84.2% | 0% | 0% | 0% |
| Extra Trees | 84.2% | 0% | 0% | 0% |
| SVM (RBF) | 78.9% | 0% | 0% | 0% |

> AdaBoost is deployed because it achieves the best F1 score and highest recall on the minority high-risk class. Models with higher accuracy but 0% recall are not useful for threat detection.
