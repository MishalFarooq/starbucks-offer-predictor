# ☕ Starbucks Offer Completion Predictor

A machine learning web app that predicts whether a customer will **complete a Starbucks promotional offer** or not, using a **Decision Tree Classification** model.

🔗 **Live App:** https://starbucks-offer-predictor-ktm8tmmiddlbqjo355vt2m.streamlit.app/

## 👩‍💻 Author

**Mishal Farooq**
GitHub: [@MishalFarooq](https://github.com/MishalFarooq)

## 📌 Project Overview

Starbucks sends promotional offers (BOGO and discount) to its customers, but not every customer completes them. This project uses customer profile, offer portfolio, and transaction transcript data to predict offer completion, so offers can be targeted to the customers most likely to use them.

## 📊 Dataset

The project uses three datasets:

- **Profile:** customer age, gender, income, and membership date
- **Portfolio:** offer type, difficulty (minimum spend), duration, reward, and channels
- **Transcript:** offers received, viewed, and completed

After cleaning and merging, the final dataset contains **61,042 offer records** with **17 input features**. Only BOGO and discount offers were used; informational offers were removed. A completion was matched to a received offer only within its duration window.

## 🌳 Model

- **Algorithm:** Decision Tree Classifier
- **max_depth:** 5
- **random_state:** 42
- **Train / Test split:** 80% / 20% (48,833 / 12,209 records), stratified
- **Target:** `completed` (1 = completed, 0 = not completed)

## 📈 Results

| Metric | Result |
| --- | --- |
| Accuracy | 71.64% |
| Precision (Completed) | 71% |
| Recall (Completed) | 81% |
| F1-Score (Completed) | 76% |

## ⭐ Feature Importance

| Feature | Importance |
| --- | --- |
| Membership Year | 57.62% |
| Income | 21.04% |
| Reward | 7.27% |
| Membership Month | 5.53% |
| Social Channel | 2.80% |

Membership year and income together explain about **79%** of the model's decisions, more than the reward itself. This suggests loyal, longer-term members should be prioritised for offers.

## 🖥️ App Features

- **Home:** project overview and model metrics
- **Predict:** enter customer and offer details and get a completion prediction with probability
- **Insights:** feature importance chart and key findings
- **Model:** model details, results, and future improvements

## 🛠️ Tech Stack

- Python
- Pandas
- Scikit-learn 1.6.1
- Streamlit

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run App.py
```

## 📁 Repository Files

- `App.py` — Streamlit web app
- `model.pkl` — trained Decision Tree model
- `feature_columns.pkl` — feature columns used in training
- `requirements.txt` — required Python libraries

## 🚀 Future Improvements

- Hyperparameter tuning with GridSearchCV and cross-validation
- Compare with Random Forest, Logistic Regression, and Gradient Boosting
- Add past transaction and offer-viewing behaviour features

---

*Educational project only. Not affiliated with Starbucks.*

**Made by Mishal Farooq**
