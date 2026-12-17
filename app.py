
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# Load dataset and saved models
@st.cache_resource
def load_resources():
    df = pd.read_csv("dataset/student-mat.csv", sep=";")

    regression_model = joblib.load(
        "models/random_forest_regressor.pkl"
    )

    classification_model = joblib.load(
        "models/random_forest_classifier.pkl"
    )

    return df, regression_model, classification_model


df, regression_model, classification_model = load_resources()

# Application title
st.title("🎓 Student Performance Prediction System")

st.write(
    "Enter student information to predict the final grade "
    "and pass/fail result."
)

st.info(
    "Pass is defined as a final grade of 10 or above. "
    "The model uses earlier grades (G1 and G2) as inputs."
)

# Input form
with st.form("student_form"):

    st.subheader("Enter Student Information")

    input_data = {}

    col1, col2 = st.columns(2)

    for index, column in enumerate(df.drop(columns=["G3"]).columns):

        with (col1 if index % 2 == 0 else col2):

            if pd.api.types.is_numeric_dtype(df[column]):
                default_value = float(df[column].median())

                input_data[column] = st.number_input(
                    column,
                    value=default_value
                )

            else:
                options = sorted(
                    df[column].dropna().unique().tolist()
                )

                default_value = df[column].mode()[0]

                default_index = options.index(default_value)

                input_data[column] = st.selectbox(
                    column,
                    options,
                    index=default_index
                )

    submitted = st.form_submit_button(
        "Predict Student Performance"
    )

# Prediction
if submitted:

    input_df = pd.DataFrame([input_data])

    predicted_grade = regression_model.predict(input_df)[0]

    pass_probability = classification_model.predict_proba(
        input_df
    )[0][1]

    classification = classification_model.predict(input_df)[0]

    st.divider()

    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Predicted Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

    with result_col2:
        if classification == 1:
            st.success("Predicted Result: PASS")
        else:
            st.error("Predicted Result: FAIL")

    st.subheader("Pass Probability")

    st.progress(float(pass_probability))

    st.write(
        f"Estimated probability of passing: "
        f"{pass_probability * 100:.2f}%"
    )

    st.caption(
        "These are machine learning estimates, not guaranteed results."
    )
