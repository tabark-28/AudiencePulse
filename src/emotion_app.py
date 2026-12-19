
import streamlit as st
import pandas as pd
import joblib
import re

from pathlib import Path

# 1. Page configuration
st.set_page_config(
    page_title="Emotion Detection in Tweets",
    page_icon="🧠",
    layout="centered"
)

# 2. Model path
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "results" / "bow_lr"
    / "bow_logistic_regression.joblib"
)

# 3. Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.is_file():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()

model = load_model()

# 4. Emotion classes
emotion_map = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

emoji_map = {
    "Sadness": "😢",
    "Joy": "😊",
    "Love": "❤️",
    "Anger": "😠",
    "Fear": "😨",
    "Surprise": "😲"
}

# 5. Use the same training preprocessing
def preprocess(text):

    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    return text

# 6. Interface
st.title("Emotion Detection in Tweets")

st.caption(
    "Natural Language Processing | "
    "Bag of Words + Logistic Regression"
)

st.divider()

tweet = st.text_area(
    "Enter a tweet",
    placeholder="I am so excited about my graduation!",
    height=140
)

# 7. Prediction
if st.button(
    "Detect Emotion",
    type="primary",
    use_container_width=True
):

    if not tweet.strip():

        st.warning("Please enter a tweet.")

    else:

        cleaned = preprocess(tweet)

        vectorizer = model.named_steps["vectorizer"]

        features = vectorizer.transform([cleaned])

        if features.nnz == 0:

            st.warning(
                "The text contains no words recognised "
                "by the trained vocabulary."
            )

        else:

            prediction = int(
                model.predict([cleaned])[0]
            )

            probabilities = model.predict_proba(
                [cleaned]
            )[0]

            emotion = emotion_map[prediction]

            classes = model.classes_

            predicted_index = list(
                classes
            ).index(prediction)

            confidence = probabilities[
                predicted_index
            ]

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Detected Emotion",
                f"{emoji_map[emotion]} {emotion}"
            )

            col2.metric(
                "Model Probability",
                f"{confidence * 100:.2f}%"
            )

            # Probability distribution
            st.subheader("Emotion Distribution")

            distribution = pd.DataFrame({
                "Emotion": [
                    emotion_map[int(c)]
                    for c in classes
                ],
                "Probability (%)": probabilities * 100
            }).sort_values(
                "Probability (%)",
                ascending=False
            )

            st.bar_chart(
                distribution,
                x="Emotion",
                y="Probability (%)",
                horizontal=True
            )

            st.dataframe(
                distribution.round(2),
                hide_index=True,
                use_container_width=True
            )

            # Save session results
            if "test_history" not in st.session_state:
                st.session_state.test_history = []

            st.session_state.test_history.append({
                "Tweet": tweet,
                "Predicted Emotion": emotion,
                "Probability (%)": round(
                    confidence * 100, 2
                )
            })

            st.caption(
                "Model probabilities are estimates, "
                "not guarantees of correctness."
            )

# 8. Testing history
if st.session_state.get("test_history"):

    st.divider()

    st.subheader("Prediction History")

    history = pd.DataFrame(
        st.session_state.test_history
    )

    st.dataframe(
        history,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Test Results",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="new_tweets_predictions.csv",
        mime="text/csv"
    )

# 9. Model information
st.divider()

st.subheader("Model Performance")

a, b, c = st.columns(3)

a.metric("Test Accuracy", "89.12%")

b.metric("Macro F1-score", "83.29%")

c.metric("Classes", "6")

st.caption(
    "Evaluation based on 1,986 independent test tweets."
)

st.info(
    "Supported emotions: Sadness, Joy, Love, "
    "Anger, Fear and Surprise."
)
