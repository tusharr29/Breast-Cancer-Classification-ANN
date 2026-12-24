
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.datasets import load_breast_cancer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Classification | ANN",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM CSS - WHITE PROFESSIONAL THEME
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #ffffff;
        color: #172033;
    }

    [data-testid="stHeader"] {
        background: rgba(255,255,255,0.96);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 1.7rem 1.8rem;
        border: 1px solid #e7eaf0;
        border-radius: 16px;
        background: #fbfcfe;
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        color: #14213d;
        margin-bottom: .35rem;
        font-size: 2.1rem;
    }

    .hero p {
        color: #5b6474;
        margin-bottom: 0;
        font-size: 1rem;
    }

    .small-muted {
        color: #687386;
        font-size: .88rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #e7eaf0;
        padding: 14px;
        border-radius: 12px;
    }

    .disclaimer {
        border-left: 4px solid #d97706;
        background: #fffaf0;
        color: #654b18;
        padding: 12px 15px;
        border-radius: 8px;
        font-size: .9rem;
    }

/* Main website */
.stApp {
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stMarkdown p {
    color: #334155 !important;
}

/* Number input fields */
[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 8px !important;
}

/* Input field controls */
[data-testid="stNumberInput"] button {
    background-color: #F8FAFC !important;
    color: #334155 !important;
}

/* Tabs */
button[data-baseweb="tab"] p {
    color: #334155 !important;
}

/* Tab container */
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #DC4555 !important;
    font-weight: 600 !important;
}

/* Main headings */
h1, h2, h3 {
    color: #172554 !important;
}

/* General text */
.stApp, .stApp label {
    font-family: Arial, sans-serif;
}

/* =================================
   GLOBAL WHITE THEME
================================= */

.stApp {
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
}

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp small {
    color: #334155 !important;
}

/* =================================
   HEADINGS
================================= */

h1, h2, h3, h4 {
    color: #172554 !important;
}

/* =================================
   RADIO BUTTONS
================================= */

[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stRadio"] span {
    color: #334155 !important;
}

/* =================================
   INPUT LABELS
================================= */

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #334155 !important;
}

/* =================================
   NUMBER INPUTS
================================= */

[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
    border: 1px solid #CBD5E1 !important;
}

[data-testid="stNumberInput"] button {
    background-color: #F8FAFC !important;
    color: #334155 !important;
}

/* =================================
   TABS
================================= */

button[data-baseweb="tab"] p,
button[data-baseweb="tab"] div {
    color: #475569 !important;
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #D13F52 !important;
    font-weight: 600 !important;
}

/* =================================
   METRIC CARDS
================================= */

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 15px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #64748B !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #172554 !important;
}

/* =================================
   BUTTONS
================================= */

.stButton button,
.stDownloadButton button {
    background-color: #D13F52 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

.stButton button p,
.stDownloadButton button p,
.stButton button span,
.stDownloadButton button span {
    color: #FFFFFF !important;
}

/* =================================
   DATAFRAME / TABLE
================================= */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
}

/* =================================
   ALERTS AND INFO BOXES
================================= */

[data-testid="stAlert"] {
    background-color: #EFF6FF !important;
}

[data-testid="stAlert"] p {
    color: #1E3A8A !important;
}

/* =================================
   FILE UPLOAD
================================= */

[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    color: #334155 !important;
}

[data-testid="stFileUploader"] p {
    color: #334155 !important;
}

/* =================================
   DIVIDERS
================================= */

hr {
    border-color: #E2E8F0 !important;
}


    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD DATASET FEATURE NAMES
# --------------------------------------------------

dataset = load_breast_cancer()

FEATURES = list(dataset.feature_names)

DEFAULTS = pd.DataFrame(
    dataset.data,
    columns=FEATURES
).median()


# --------------------------------------------------
# MODEL AND SCALER PATHS
# --------------------------------------------------

MODEL_PATH = Path("artifacts/breast_cancer_ann.keras")

SCALER_PATH = Path("artifacts/standard_scaler.joblib")


@st.cache_resource
def load_pipeline():

    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None

    model = tf.keras.models.load_model(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


model, scaler = load_pipeline()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>Breast Cancer Classification</h1>
        <p>
        An interactive demonstration of an Artificial
        Neural Network built with TensorFlow and Streamlit.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

left, right = st.columns([1.5, 1])

with left:

    st.subheader("About this project")

    st.write(
        """
        This application accepts 30 numerical measurements
        from the Wisconsin Diagnostic Breast Cancer dataset
        and processes them using a trained Artificial Neural Network.

        You can enter one observation manually or upload a CSV
        file containing multiple observations.
        """
    )

with right:

    st.subheader("Model at a glance")

    st.markdown(
        """
        - **Model:** Feed-forward ANN
        - **Input features:** 30
        - **Hidden layers:** 64 and 32 neurons
        - **Output:** Sigmoid probability
        - **Optimizer:** Adam
        """
    )


st.markdown(
    """
    <div class="disclaimer">
    <b>Educational use only.</b> This model is not a medical
    device, has not been clinically validated, and must not be
    used to diagnose, screen, or make treatment decisions.
    Consult a qualified healthcare professional for medical concerns.
    </div>
    """,
    unsafe_allow_html=True,
)


st.divider()


# --------------------------------------------------
# CHECK MODEL AVAILABILITY
# --------------------------------------------------

if model is None or scaler is None:

    st.warning(
        "Trained model files are missing. "
        "Save your ANN model and StandardScaler "
        "inside the artifacts folder."
    )

    st.code(
        """
from pathlib import Path
import joblib

Path("artifacts").mkdir(exist_ok=True)

model.save("artifacts/breast_cancer_ann.keras")

joblib.dump(
    scaler,
    "artifacts/standard_scaler.joblib"
)
        """,
        language="python"
    )

    st.stop()


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def show_predictions(frame: pd.DataFrame):

    if frame.empty:

        st.error("There are no rows to predict.")

        return

    if frame.columns.duplicated().any():

        st.error(
            "Duplicate column names detected. "
            "Please correct the CSV."
        )

        return

    missing = [
        col for col in FEATURES
        if col not in frame.columns
    ]

    if missing:

        st.error(
            f"Missing required feature columns: "
            f"{', '.join(missing)}"
        )

        return

    try:

        values = frame[FEATURES].apply(
            pd.to_numeric,
            errors="raise"
        )

        if not np.isfinite(
            values.to_numpy(dtype=float)
        ).all():

            st.error(
                "Inputs must contain valid finite numbers. "
                "Remove blanks, NaN or infinite values."
            )

            return

        # Scale input using the original training scaler
        scaled = scaler.transform(values)

        # Predict using trained ANN
        probabilities_benign = (
            model.predict(scaled, verbose=0).reshape(-1)
        )

        probabilities_benign = np.clip(
            probabilities_benign, 0, 1
        )

        # Generate predictions
        predictions = np.where(
            probabilities_benign >= 0.5,
            "Benign (model class 1)",
            "Malignant (model class 0)"
        )

        results = pd.DataFrame({

            "Prediction": predictions,

            "Model probability - benign":
                probabilities_benign,

            "Model probability - malignant":
                1 - probabilities_benign

        })

        # Display results
        st.subheader("Model output")

        st.dataframe(
            results.style.format({
                "Model probability - benign": "{:.2%}",
                "Model probability - malignant": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # Single prediction metrics
        if len(results) == 1:

            p_benign = float(
                probabilities_benign[0]
            )

            p_malignant = 1 - p_benign

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Model probability - benign",
                    f"{p_benign:.2%}"
                )

            with col2:

                st.metric(
                    "Model probability - malignant",
                    f"{p_malignant:.2%}"
                )

            st.progress(
                float(np.clip(p_benign, 0, 1))
            )

        # Download results
        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download prediction results",
            data=csv,
            file_name="ann_prediction_results.csv",
            mime="text/csv"
        )

        st.caption(
            "These are model outputs, not a clinical "
            "interpretation or diagnosis."
        )

    except Exception as exc:

        st.error(
            f"Could not process submitted data: {exc}"
        )


# --------------------------------------------------
# USER INPUT SECTION
# --------------------------------------------------

st.subheader("Make a prediction")

st.caption(
    "Choose an input method. The application requires "
    "all 30 numerical features."
)

input_method = st.radio(
    "Select input method",
    [
        "Enter values manually",
        "Upload a CSV file"
    ],
    horizontal=True
)


# --------------------------------------------------
# MANUAL INPUT
# --------------------------------------------------

if input_method == "Enter values manually":

    st.info(
        "Enter the 30 measurements using the same units "
        "and definitions as the Wisconsin Diagnostic dataset. "
        "Median values are provided as editable examples."
    )

    with st.form("manual_input_form"):

        tabs = st.tabs([
            "Mean measurements",
            "Standard error",
            "Worst measurements"
        ])

        submitted_values = {}

        groups = [
            FEATURES[:10],
            FEATURES[10:20],
            FEATURES[20:30]
        ]

        for tab, group in zip(tabs, groups):

            with tab:

                cols = st.columns(2)

                for idx, feature in enumerate(group):

                    with cols[idx % 2]:

                        submitted_values[feature] = (
                            st.number_input(
                                feature.title(),
                                value=float(
                                    DEFAULTS[feature]
                                ),
                                format="%.6f",
                                key=f"manual_{feature}",
                                help=(
                                    "Dataset feature value. "
                                    "Replace the example with "
                                    "your input."
                                )
                            )
                        )

        submitted = st.form_submit_button(
            "Run ANN prediction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [submitted_values],
            columns=FEATURES
        )

        show_predictions(input_df)


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

else:

    st.write(
        """
        Upload a CSV file containing one observation per row
        and all 30 required feature columns.
        """
    )

    # Download template
    template = pd.DataFrame([
        {
            feature: float(DEFAULTS[feature])
            for feature in FEATURES
        }
    ])

    st.download_button(
        "Download CSV input template",
        data=template.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="breast_cancer_input_template.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            user_df = pd.read_csv(uploaded)

            st.write("Preview of uploaded data")

            st.dataframe(
                user_df.head(),
                use_container_width=True
            )

            if st.button(
                "Predict uploaded rows",
                type="primary"
            ):

                show_predictions(user_df)

        except Exception as exc:

            st.error(
                f"Unable to read CSV file: {exc}"
            )


# --------------------------------------------------
# TECHNOLOGIES USED
# --------------------------------------------------

st.divider()

st.subheader("Technologies used")

tech = st.columns(4)

technologies = [
    (
        "Python",
        "Application logic"
    ),
    (
        "TensorFlow / Keras",
        "ANN model and inference"
    ),
    (
        "Scikit-learn",
        "Scaling and dataset utilities"
    ),
    (
        "Streamlit",
        "Interactive web interface"
    )
]

for col, (name, detail) in zip(
    tech,
    technologies
):

    with col:

        st.markdown(f"**{name}**")

        st.caption(detail)


# --------------------------------------------------
# MODEL WORKFLOW
# --------------------------------------------------

st.subheader("Model workflow")

st.markdown(
    """
    **User Input → Feature Validation → StandardScaler
    → Trained ANN → Class Probabilities → Results**
    """
)

st.caption(
    "The scaler used here must be the exact StandardScaler "
    "fitted during model training."
)


# --------------------------------------------------
# DATASET AND MODEL DETAILS
# --------------------------------------------------

with st.expander("About the dataset and model"):

    st.write(
        """
        The project uses the Wisconsin Diagnostic Breast Cancer
        dataset available through Scikit-learn.

        - Observations: 569
        - Numerical features: 30
        - Target 0: Malignant
        - Target 1: Benign
        """
    )

    st.write(
        """
        ANN architecture:

        Input (30) → Dense (64, ReLU) → Dropout (0.20)
        → Dense (32, ReLU) → Dense (1, Sigmoid)
        """
    )

    st.write(
        """
        A 0.50 probability threshold is used for the
        displayed class label. This is a project setting,
        not a clinically validated decision threshold.
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Built as a learning and portfolio project | "
    "Artificial Neural Network Classification"
)
