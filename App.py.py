import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Starbucks Offer Completion Predictor", page_icon="☕", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #F2F0EB; }
h1, h2, h3 { color: #00704A; }
.stButton>button { background-color: #00704A; color: white; width: 100%; border-radius: 10px; height: 3em; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    return model, feature_columns

try:
    model, feature_columns = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

st.title("☕ Starbucks Offer Completion Predictor")
st.write("A Decision Tree machine learning app that predicts whether a customer will complete a Starbucks promotional offer.")

tab_home, tab_predict, tab_insights, tab_model = st.tabs(["🏠 Home", "🔮 Predict", "📊 Insights", "🌳 Model"])

with tab_home:
    st.header("Project Overview")
    st.write("""
    Starbucks sends promotional offers (BOGO and discount) to customers, but not every customer completes them.
    This app uses a Decision Tree Classification model trained on **61,042 offer records** to predict
    offer completion from customer and offer characteristics.
    """)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "71.64%")
    c2.metric("Precision", "71%")
    c3.metric("Recall", "81%")
    c4.metric("F1-Score", "76%")
    st.subheader("Dataset")
    st.write("""
    - **Profile:** age, gender, income, membership date
    - **Portfolio:** offer type, difficulty, duration, reward, channels
    - **Transcript:** offers received and completed
    """)
    st.info("Go to the Predict tab, enter customer and offer details, and click Predict.")

with tab_predict:
    st.header("Predict Offer Completion")
    if not model_loaded:
        st.error(f"Model load nahi hua: {load_error}")
        st.write("Check karo ke model.pkl aur feature_columns.pkl app.py ke sath hain aur scikit-learn==1.6.1 install hai.")
    else:
        st.subheader("Customer Information")
        col1, col2 = st.columns(2)
        with col1:
            age = st.slider("Age", 18, 101, 54)
            income = st.slider("Income ($)", 30000, 120000, 64000, step=1000)
            gender = st.selectbox("Gender", ["F", "M", "O"])
        with col2:
            membership_year = st.selectbox("Membership Year", list(range(2013, 2019)), index=4)
            membership_month = st.slider("Membership Month", 1, 12, 7)
            time = st.slider("Offer Received Time (hours)", 0, 714, 168)

        st.subheader("Offer Information")
        col3, col4 = st.columns(2)
        with col3:
            offer_type = st.selectbox("Offer Type", ["bogo", "discount"])
            reward = st.selectbox("Reward ($)", [0, 2, 3, 5, 10], index=2)
            difficulty = st.selectbox("Difficulty / Minimum Spend ($)", [0, 5, 7, 10, 15, 20], index=1)
        with col4:
            duration = st.selectbox("Duration (days)", [3, 4, 5, 7, 10], index=3)
            channels = st.multiselect("Channels", ["email", "mobile", "social", "web"],
                                        default=["email", "mobile", "social"])

        if st.button("Predict Offer Completion"):
            input_data = {
                "time": time, "duration_hours": duration * 24, "age": age, "income": income,
                "membership_year": membership_year, "membership_month": membership_month,
                "difficulty": difficulty, "reward": reward,
                "email": int("email" in channels), "mobile": int("mobile" in channels),
                "social": int("social" in channels), "web": int("web" in channels),
                "gender_F": int(gender == "F"), "gender_M": int(gender == "M"), "gender_O": int(gender == "O"),
                "offer_type_bogo": int(offer_type == "bogo"),
                "offer_type_discount": int(offer_type == "discount"),
            }
            input_df = pd.DataFrame([input_data]).reindex(columns=feature_columns, fill_value=0)
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1] * 100

            st.subheader("Prediction Result")
            if prediction == 1:
                st.success(f"✅ Offer Likely COMPLETED — Probability: {probability:.1f}%")
            else:
                st.error(f"❌ Offer Likely NOT Completed — Completion Probability: {probability:.1f}%")
            st.progress(int(probability))
            with st.expander("Input Features (17) sent to model"):
                st.dataframe(input_df)

with tab_insights:
    st.header("Insights")
    st.subheader("Feature Importance")
    importance = pd.DataFrame({
        "Feature": ["Membership Year", "Income", "Reward", "Membership Month", "Social Channel"],
        "Importance (%)": [57.62, 21.04, 7.27, 5.53, 2.80],
    }).set_index("Feature")
    st.bar_chart(importance)
    st.write("""
    - **Membership Year (57.62%)** is the strongest predictor of offer completion.
    - **Income (21.04%)** is second: purchasing capacity matters.
    - Together they explain about **79%** of the model's decisions, more than the reward itself.
    - This suggests loyal, longer-term members should be prioritised for offers.
    """)

with tab_model:
    st.header("Model Details")
    st.write("""
    - **Algorithm:** Decision Tree Classifier
    - **max_depth:** 5, **random_state:** 42
    - **Train / Test split:** 80% / 20% (48,833 / 12,209 records), stratified
    - **Features:** 17 input features
    - **Target:** completed (1 = completed, 0 = not completed)
    - Only **bogo** and **discount** offers were used; informational offers were removed.
    - A completion was matched to a received offer only within its duration window.
    """)
    results = pd.DataFrame({
        "Metric": ["Accuracy", "Precision (Completed)", "Recall (Completed)", "F1-Score (Completed)"],
        "Result": ["71.64%", "71%", "81%", "76%"],
    })
    st.table(results)
    st.subheader("Future Improvements")
    st.write("""
    - Hyperparameter tuning with GridSearchCV and cross-validation
    - Compare with Random Forest, Logistic Regression and Gradient Boosting
    - Add past transaction and offer-viewing behaviour features
    """)

st.markdown("---")
st.caption("Educational project only. Not affiliated with Starbucks.")
