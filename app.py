import streamlit as st
from html import escape
import re

from inference import (
    MODELS,
    COUNTRIES,
    ARABIC,
    ARCHIVES,
    Predictor
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Arabic Dialect Lab",
    page_icon="🌐",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.html("""
<style>

.stApp {
    background-color: #F5F7FB;
}

.block-container {
    max-width: 1300px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        120deg,
        #13283F,
        #174E63,
        #16766F
    );
    padding: 35px 40px;
    border-radius: 20px;
    margin-bottom: 30px;
    color: white;
    box-shadow: 0 8px 25px #14243A20;
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 750;
    margin: 8px 0;
}

.hero p {
    color: #D4E6EC;
    font-size: 17px;
    margin-bottom: 20px;
}

.hero-label {
    color: #A9EEE3;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 2px;
}

.tag {
    display: inline-block;
    padding: 8px 15px;
    background: #FFFFFF20;
    border: 1px solid #FFFFFF25;
    border-radius: 20px;
    margin-right: 8px;
    margin-bottom: 5px;
    font-size: 13px;
    color: white;
}

.section-title {
    color: #14243A;
    font-size: 26px;
    font-weight: 700;
    margin-bottom: 18px;
}

[data-testid="stForm"] {
    background-color: white;
    padding: 25px;
    border: 1px solid #DCE5EF;
    border-radius: 18px;
    box-shadow: 0 4px 15px #14243A08;
}

[data-testid="stTextArea"] textarea {
    direction: rtl;
    text-align: right;
    font-size: 21px;
    line-height: 1.8;
    background-color: #F8FAFC;
    color: #14243A;
    border-radius: 10px;
}

[data-testid="stSelectbox"] {
    margin-bottom: 12px;
}

[data-testid="stFormSubmitButton"] button {
    background-color: #087D73;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 50px;
    font-size: 16px;
    font-weight: 600;
    transition: all 0.2s ease;
}

[data-testid="stFormSubmitButton"] button:hover {
    background-color: #05665E;
    color: white;
    box-shadow: 0 4px 12px #087D7330;
}

.result-card {
    background-color: white;
    border: 1px solid #DCE5EF;
    border-left: 6px solid #087D73;
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 22px;
    min-height: 220px;
    box-shadow: 0 4px 15px #14243A08;
}

.result-label {
    color: #087D73;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1.5px;
}

.result-title {
    color: #14243A;
    font-size: 38px;
    font-weight: bold;
    margin-top: 12px;
}

.arabic-name {
    color: #087D73;
    font-size: 30px;
    font-weight: bold;
    margin-bottom: 15px;
}

.result-info {
    color: #64748B;
    font-size: 14px;
    line-height: 1.9;
}

.confidence {
    display: inline-block;
    background: #E4F5F1;
    color: #087D73;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 15px;
    font-weight: 600;
    margin-top: 10px;
}

.empty-card {
    background-color: white;
    border: 1px dashed #BBCDD9;
    padding: 45px 25px;
    border-radius: 16px;
    min-height: 280px;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}

.empty-icon {
    font-size: 48px;
    margin-bottom: 15px;
}

.empty-title {
    color: #14243A;
    font-size: 23px;
    font-weight: 650;
    margin-bottom: 12px;
}

.empty-description {
    color: #64748B;
    font-size: 14px;
    line-height: 1.8;
}

.error-card {
    background: #FFF1F2;
    border: 1px solid #FECDD3;
    border-radius: 15px;
    padding: 25px;
    color: #9F1239;
}

.error-title {
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 10px;
}

.prediction-heading {
    color: #14243A;
    font-size: 20px;
    font-weight: 650;
    margin: 15px 0;
}

.prediction-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #14243A;
    font-size: 15px;
    font-weight: 600;
    margin-top: 12px;
    margin-bottom: 7px;
}

.progress-background {
    background: #DFE7EB;
    border-radius: 10px;
    height: 9px;
    margin-bottom: 15px;
    overflow: hidden;
}

.progress-fill {
    background: linear-gradient(
        90deg,
        #087D73,
        #36B5A4
    );
    height: 100%;
    border-radius: 10px;
}

.footer {
    margin-top: 45px;
    padding: 22px;
    border-top: 1px solid #DCE5EF;
    color: #64748B;
    text-align: center;
    font-size: 13px;
}

</style>
""")


# ==================================================
# MODEL LOADING AND CACHE
# ==================================================

@st.cache_resource(
    show_spinner=False,
    max_entries=1
)
def load_model(model_id):

    return Predictor(model_id)


# ==================================================
# HEADER
# ==================================================

st.html("""
<div class="hero">

    <div class="hero-label">
        NATURAL LANGUAGE PROCESSING PROJECT
    </div>

    <h1>Arabic Dialect Lab</h1>

    <p>
        Identify Arabic dialects using machine learning
        and deep learning models.
    </p>

    <span class="tag">
        18 Arabic Dialects
    </span>

    <span class="tag">
        4 Classification Models
    </span>

    <span class="tag">
        Real-Time Prediction
    </span>

</div>
""")


# ==================================================
# MAIN PAGE LAYOUT
# ==================================================

left, right = st.columns(
    [1, 1.1],
    gap="large"
)


# ==================================================
# RIGHT SIDE - ANALYZE TEXT
# ==================================================

with right:

    st.html("""
    <div class="section-title">
        Analyze Text
    </div>
    """)

    with st.form("prediction_form"):

        selected_model = st.selectbox(
            "Select a classification model",
            options=list(MODELS.keys()),
            index=2
        )

        user_text = st.text_area(
            "Enter Arabic text",
            placeholder="مثال: إزيك عامل إيه النهارده؟",
            height=200,
            max_chars=4000
        )

        predict_button = st.form_submit_button(
            "Predict Dialect",
            use_container_width=True,
            type="primary"
        )

    st.caption(
        "Enter a conversational Arabic sentence "
        "for dialect identification."
    )

    if predict_button:

        st.session_state.pop(
            "prediction", None
        )

        st.session_state.pop(
            "error", None
        )

        if not re.search(
            r"[\u0621-\u063a\u0641-\u064a"
            r"\u066e-\u06d3\u06fa-\u06fc]",
            user_text
        ):

            st.session_state["error"] = {
                "title": "Invalid Input",
                "message": (
                    "Please enter valid Arabic text."
                )
            }

        else:

            model_id = MODELS[selected_model]

            try:

                with st.spinner(
                    "Analyzing Arabic dialect..."
                ):

                    model = load_model(model_id)

                    predictions, score_type = (
                        model.predict(
                            user_text.strip()
                        )
                    )

                    st.session_state["prediction"] = {
                        "model": selected_model,
                        "predictions": predictions,
                        "score_type": score_type
                    }

            except FileNotFoundError as error:

                st.session_state["error"] = {
                    "title": "Model Not Available",
                    "message": (
                        f"Check models/{model_id}/. "
                        f"Required archive: "
                        f"{ARCHIVES[model_id]}. "
                        f"Details: {error}"
                    )
                }

            except ModuleNotFoundError as error:

                st.session_state["error"] = {
                    "title": "Missing Python Library",
                    "message": str(error)
                }

            except Exception as error:

                st.session_state["error"] = {
                    "title": "Prediction Error",
                    "message": str(error)
                }


# ==================================================
# LEFT SIDE - PREDICTION RESULTS
# ==================================================

with left:

    st.html("""
    <div class="section-title">
        Prediction Results
    </div>
    """)

    # ----------------------------------------------
    # ERROR STATE
    # ----------------------------------------------

    if "error" in st.session_state:

        error = st.session_state["error"]

        st.html(f"""
        <div class="error-card">

            <div class="error-title">
                {escape(error["title"])}
            </div>

            <div>
                {escape(error["message"])}
            </div>

        </div>
        """)

    # ----------------------------------------------
    # PREDICTION STATE
    # ----------------------------------------------

    elif "prediction" in st.session_state:

        result = st.session_state["prediction"]

        predictions = result["predictions"]

        score_type = result["score_type"]

        dialect_code, score = predictions[0]

        country = COUNTRIES[dialect_code]

        arabic_country = ARABIC[dialect_code]

        if score_type == "Probability":

            score_display = f"{score * 100:.2f}%"

        else:

            score_display = f"{score:.4f}"

        st.html(f"""
        <div class="result-card">

            <div class="result-label">
                PREDICTED DIALECT
            </div>

            <div class="result-title">
                {escape(country)}
            </div>

            <div class="arabic-name">
                {escape(arabic_country)}
            </div>

            <div class="result-info">
                Dialect Code:
                {escape(dialect_code)}
                <br>
                Model:
                {escape(result["model"])}
            </div>

            <div class="confidence">
                {escape(score_type)}:
                {score_display}
            </div>

        </div>
        """)

        # TOP 3 PREDICTIONS

        st.html("""
        <div class="prediction-heading">
            Top 3 Predictions
        </div>
        """)

        for code, value in predictions:

            country_name = COUNTRIES[code]

            if score_type == "Probability":

                percentage = max(
                    0,
                    min(float(value) * 100, 100)
                )

                st.html(f"""
                <div class="prediction-row">

                    <span>
                        {escape(country_name)}
                    </span>

                    <span>
                        {percentage:.2f}%
                    </span>

                </div>

                <div class="progress-background">

                    <div
                        class="progress-fill"
                        style="width:{percentage}%;">
                    </div>

                </div>
                """)

            else:

                st.write(
                    f"**{country_name}** — "
                    f"Score: {value:.4f}"
                )

        if score_type == "Decision score":

            st.caption(
                "SVM decision scores are not "
                "probabilities."
            )

        else:

            st.caption(
                "Model probability does not guarantee "
                "prediction correctness."
            )

    # ----------------------------------------------
    # INITIAL EMPTY STATE
    # ----------------------------------------------

    else:

        st.html("""
        <div class="empty-card">

            <div class="empty-icon">
                🌐
            </div>

            <div class="empty-title">
                Your prediction will appear here
            </div>

            <div class="empty-description">
                Select a classification model,
                enter Arabic text and click
                Predict Dialect.
            </div>

        </div>
        """)


# ==================================================
# FOOTER
# ==================================================

st.html("""
<div class="footer">

    Arabic Dialect Identification
    &nbsp; | &nbsp;

    NLP Course Project
    &nbsp; | &nbsp;

    Machine Learning & Deep Learning

</div>
""")