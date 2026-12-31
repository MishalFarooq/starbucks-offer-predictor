# ☕ Starbucks Offer Completion Predictor

A Decision Tree machine learning app that predicts whether a customer will complete a Starbucks promotional offer (BOGO or discount).

## 📊 Model Performance
- **Accuracy:** 71.64%
- **Precision (Completed):** 71%
- **Recall (Completed):** 81%
- **F1-Score (Completed):** 76%

## 🌳 Model Details
- **Algorithm:** Decision Tree Classifier
- **max_depth:** 5, **random_state:** 42
- **Dataset:** 61,042 offer records (Profile + Portfolio + Transcript)
- **Train / Test split:** 80% / 20% (48,833 / 12,209), stratified
- **Features:** 17 input features

## 🔍 Top Features
| Feature | Importance |
|---|---|
| Membership Year | 57.62% |
| Income | 21.04% |
| Reward | 7.27% |
| Membership Month | 5.53% |
| Social Channel | 2.80% |

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Files
- `app.py` — Streamlit app (Home, Predict, Insights, Model tabs)
- `model.pkl` — trained Decision Tree model
- `feature_columns.pkl` — feature order used in training
- `requirements.txt` — dependencies

*Educational project only. Not affiliated with Starbucks.*
