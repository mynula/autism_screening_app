from __future__ import annotations

import html
import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from tensorflow.keras.models import load_model


APP_DIR = Path(__file__).resolve().parent
QUESTIONNAIRE_MODEL_PATH = APP_DIR / "mchat_model.pkl"
LOGO_PATH = APP_DIR / "assets" / "cscl_logo.webp"
IMAGE_MODEL_CANDIDATES = (APP_DIR / "image_model.keras", APP_DIR / "image_model.h5")
DATASET_CANDIDATES = (
    APP_DIR / "mchat_realistic_dataset_4000.csv",
    APP_DIR / "mchat_dataset.csv",
    APP_DIR / "dataset.csv",
)

FEATURES = [f"Q{i}" for i in range(1, 24)]
QUESTIONS = [
    "Does your child enjoy being swung?",
    "Does your child take interest in other children?",
    "Does your child like climbing?",
    "Does your child enjoy playing peek-a-boo?",
    "Does your child engage in pretend play?",
    "Does your child point to ask for something?",
    "Does your child point to indicate interest?",
    "Does your child play properly with toys?",
    "Does your child bring objects to show you?",
    "Does your child make eye contact?",
    "Does your child seem oversensitive to noise?",
    "Does your child smile in response?",
    "Does your child imitate you?",
    "Does your child respond to their name?",
    "Does your child follow pointing?",
    "Does your child walk normally?",
    "Does your child look where others are looking?",
    "Does your child make unusual finger movements?",
    "Does your child try to attract attention?",
    "Have you wondered if your child may have hearing concerns?",
    "Does your child understand what people say?",
    "Does your child stare at nothing?",
    "Does your child check your reaction?",
]
QUESTION_MAP = dict(zip(FEATURES, QUESTIONS))
QUESTION_GROUPS = {
    "Social Interaction": [2, 4, 5, 8, 9, 10, 12, 17, 19, 23],
    "Communication": [6, 7, 13, 14, 15, 20, 21],
    "Motor & Play": [1, 3, 16, 18],
    "Sensory & Attention": [11, 22],
}


st.set_page_config(
    page_title="Multimodal Autism Screening",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --medical-blue: #0b5cad;
        --medical-blue-dark: #063b71;
        --medical-blue-soft: #eaf4ff;
        --clinical-cyan: #16a3c7;
        --ink: #102033;
        --muted: #5f6f82;
        --border: #d8e7f5;
        --surface: #ffffff;
        --page: #f5f9fd;
        --danger: #b42318;
        --success: #087443;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at top right, rgba(22, 163, 199, 0.12), transparent 32rem),
            linear-gradient(180deg, #f8fbff 0%, var(--page) 100%);
    }

    .block-container {
        max-width: 1240px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #eef7ff 100%);
        border-right: 1px solid var(--border);
    }

    .logo-placeholder {
        padding: 1rem 1rem 0.85rem;
        margin: 0.25rem 0 1.25rem;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: #ffffff;
        box-shadow: 0 12px 30px rgba(11, 92, 173, 0.08);
    }

    .brand-logo {
        width: 100%;
        max-height: 76px;
        object-fit: contain;
        display: block;
        margin: 0 auto 0.65rem;
    }

    .logo-copy {
        text-align: center;
    }

    .logo-copy strong {
        display: block;
        color: var(--medical-blue-dark);
        font-size: 1.02rem;
    }

    .logo-copy span {
        color: var(--muted);
        font-size: 0.82rem;
    }

    .hero-panel {
        padding: 2rem;
        border-radius: 26px;
        background: linear-gradient(135deg, var(--medical-blue-dark), var(--medical-blue));
        color: #ffffff;
        box-shadow: 0 20px 50px rgba(6, 59, 113, 0.2);
        margin-bottom: 1.3rem;
    }

    .hero-panel h1 {
        font-size: 2.45rem;
        line-height: 1.08;
        margin: 0 0 0.65rem;
        color: #ffffff;
        letter-spacing: 0;
    }

    .hero-panel p {
        max-width: 780px;
        margin: 0;
        color: rgba(255, 255, 255, 0.86);
        font-size: 1.02rem;
    }

    .clinical-card {
        padding: 1.35rem;
        border: 1px solid var(--border);
        border-radius: 22px;
        background: rgba(255, 255, 255, 0.94);
        box-shadow: 0 16px 38px rgba(32, 73, 115, 0.08);
        margin-bottom: 1rem;
    }

    .section-kicker {
        color: var(--medical-blue);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--ink);
        margin: 0 0 0.25rem;
    }

    .small-note {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.5;
        margin: 0 0 1rem;
    }

    .question-row {
        padding: 0.85rem 0;
        border-bottom: 1px solid #edf4fb;
    }

    .question-row:last-child {
        border-bottom: 0;
    }

    .question-label {
        color: var(--ink);
        font-weight: 650;
        line-height: 1.38;
        padding-top: 0.25rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem;
        background: #ffffff;
        box-shadow: 0 10px 24px rgba(32, 73, 115, 0.06);
    }

    div[data-testid="stMetricValue"] {
        color: var(--medical-blue-dark);
        font-size: 1.75rem;
        font-weight: 800;
    }

    .risk-box {
        border-radius: 24px;
        padding: 1.45rem 1.6rem;
        margin: 0.5rem 0 1.1rem;
        box-shadow: 0 16px 36px rgba(16, 32, 51, 0.12);
    }

    .risk-box h3 {
        margin: 0 0 0.35rem;
        color: inherit;
        font-size: 1.55rem;
    }

    .risk-box p {
        margin: 0;
        font-size: 1.02rem;
    }

    .risk-high {
        color: #7a271a;
        border: 1px solid #fecdca;
        background: linear-gradient(135deg, #fff3f0, #ffe2df);
    }

    .risk-low {
        color: #065f46;
        border: 1px solid #abefc6;
        background: linear-gradient(135deg, #ecfdf3, #d9fbe8);
    }

    .image-frame {
        border-radius: 20px;
        padding: 0.75rem;
        background: linear-gradient(135deg, #eaf4ff, #ffffff);
        border: 1px solid var(--border);
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.8);
    }

    .stButton > button,
    .stDownloadButton > button,
    button[kind="primary"] {
        border-radius: 14px !important;
        font-weight: 750 !important;
        border: 0 !important;
        background: linear-gradient(135deg, var(--medical-blue), var(--clinical-cyan)) !important;
        box-shadow: 0 12px 24px rgba(11, 92, 173, 0.2) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.45rem 1rem;
        background: #ffffff;
        border: 1px solid var(--border);
    }

    .stTextInput input,
    .stNumberInput input,
    textarea {
        border-radius: 12px !important;
        border-color: var(--border) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_questionnaire_model() -> Any:
    if not QUESTIONNAIRE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Questionnaire model not found at {QUESTIONNAIRE_MODEL_PATH.name}. "
            "Place mchat_model.pkl in the same folder as app.py."
        )
    return joblib.load(QUESTIONNAIRE_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_image_model_resource() -> Any:
    for model_path in IMAGE_MODEL_CANDIDATES:
        if model_path.exists():
            return load_model(model_path)
    expected = " or ".join(path.name for path in IMAGE_MODEL_CANDIDATES)
    raise FileNotFoundError(
        f"Image model not found. Place {expected} in the same folder as app.py."
    )


@st.cache_data(show_spinner=False)
def load_background_data() -> pd.DataFrame | None:
    for dataset_path in DATASET_CANDIDATES:
        if dataset_path.exists():
            df = pd.read_csv(dataset_path)
            return df.drop(columns=["label"], errors="ignore")
    return None


@st.cache_resource(show_spinner=False)
def load_shap_explainer(_model: Any) -> shap.TreeExplainer:
    return shap.TreeExplainer(_model)


def get_feature_names(model: Any, background_data: pd.DataFrame | None) -> list[str]:
    if background_data is not None and background_data.shape[1] == 23:
        return list(background_data.columns)
    if hasattr(model, "feature_names_in_") and len(model.feature_names_in_) == 23:
        return list(model.feature_names_in_)
    return FEATURES


def encode_answer(answer: str) -> int:
    return 1 if answer == "Yes" else 0


def predict_questionnaire(model: Any, answers: list[int], feature_names: list[str]) -> tuple[int, float, pd.DataFrame]:
    input_df = pd.DataFrame([answers], columns=feature_names)
    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])
    return pred, prob, input_df


def preprocess_image(image_file: Any) -> np.ndarray:
    image = Image.open(image_file).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def predict_image(model: Any, image_file: Any, threshold: float = 0.6) -> tuple[int, float]:
    image_array = preprocess_image(image_file)
    raw_output = model.predict(image_array, verbose=0)
    prob = float(np.ravel(raw_output)[0])
    pred = 1 if prob > threshold else 0
    return pred, prob


def fusion_predict(
    questionnaire_model: Any,
    image_model: Any,
    questionnaire_answers: list[int],
    image_file: Any,
    feature_names: list[str],
    w_q: float = 0.75,
    w_i: float = 0.25,
) -> dict[str, Any]:
    q_pred, q_prob, input_df = predict_questionnaire(questionnaire_model, questionnaire_answers, feature_names)
    i_pred, i_prob = predict_image(image_model, image_file)

    final_score = (w_q * q_prob) + (w_i * i_prob)
    final_pred = 1 if final_score >= 0.5 else 0

    return {
        "questionnaire_pred": q_pred,
        "questionnaire_prob": q_prob,
        "questionnaire_input": input_df,
        "image_pred": i_pred,
        "image_prob": i_prob,
        "final_score": float(final_score),
        "final_pred": final_pred,
    }


def extract_risk_shap_values(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1][0], dtype=float)

    values = np.asarray(shap_values)
    if values.ndim == 3:
        return np.asarray(values[0, :, 1], dtype=float)
    if values.ndim == 2:
        return np.asarray(values[0], dtype=float)
    return np.asarray(values, dtype=float)


def explain_questionnaire(
    explainer: shap.TreeExplainer,
    input_df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shap_values = explainer.shap_values(input_df)
    values = extract_risk_shap_values(shap_values)

    shap_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Question": [QUESTION_MAP.get(feature, feature) for feature in feature_names],
            "SHAP_Value": values,
            "Input": input_df.iloc[0].to_numpy(),
        }
    )

    top_positive = shap_df.sort_values(by="SHAP_Value", ascending=False).head(3)
    top_negative = shap_df.sort_values(by="SHAP_Value", ascending=True).head(3)
    return top_positive, top_negative


def result_label(prediction: int) -> str:
    return "High Autism Risk" if prediction == 1 else "Low Autism Risk"


def format_probability(value: float) -> str:
    return f"{value * 100:.1f}%"


def safe_text(value: Any) -> str:
    return html.escape(str(value))


@st.cache_data(show_spinner=False)
def get_logo_data_uri() -> str:
    if not LOGO_PATH.exists():
        return ""
    encoded_logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{encoded_logo}"


def screening_timestamp() -> str:
    return datetime.now().strftime("%B %d, %Y at %I:%M %p")


def validate_patient_profile(name: str, age: int, mobile: str, address: str) -> list[str]:
    errors = []
    if not name.strip():
        errors.append("Patient full name is required.")
    if age <= 0:
        errors.append("Age must be greater than 0.")
    if not mobile.strip():
        errors.append("Mobile number is required.")
    if not address.strip():
        errors.append("Residential address is required.")
    return errors


def get_answer_progress() -> tuple[int, float]:
    answered = sum(1 for idx in range(1, 24) if st.session_state.get(f"q_{idx}") in {"Yes", "No"})
    return answered, answered / 23


def generate_pdf(
    patient_profile: dict[str, Any],
    screening_date: str,
    result_text: str,
    final_score: float,
    questionnaire_prob: float,
    image_prob: float,
    top_pos: pd.DataFrame,
    top_neg: pd.DataFrame,
) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ClinicalNote",
            parent=styles["Normal"],
            textColor=colors.HexColor("#475467"),
            leading=14,
        )
    )

    patient_table = Table(
        [
            ["Patient Name", safe_text(patient_profile["name"])],
            ["Age", safe_text(patient_profile["age"])],
            ["Mobile", safe_text(patient_profile["mobile"])],
            ["Residential Address", safe_text(patient_profile["address"])],
            ["Date of Screening", safe_text(screening_date)],
        ],
        colWidths=[1.9 * inch, 4.3 * inch],
    )
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf4ff")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#063b71")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c8dff2")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    content = [
        Paragraph("Multimodal Autism Screening Report", styles["Title"]),
        Spacer(1, 10),
        patient_table,
        Spacer(1, 16),
        Paragraph(f"<b>Final Result:</b> {safe_text(result_text)}", styles["Normal"]),
        Paragraph(f"<b>Fusion Score:</b> {format_probability(final_score)}", styles["Normal"]),
        Paragraph(
            f"<b>Questionnaire Probability:</b> {format_probability(questionnaire_prob)}",
            styles["Normal"],
        ),
        Paragraph(f"<b>Image Probability:</b> {format_probability(image_prob)}", styles["Normal"]),
        Spacer(1, 16),
    ]

    summary_table = Table(
        [
            ["Component", "Weight", "Risk Probability"],
            ["Questionnaire", "75%", format_probability(questionnaire_prob)],
            ["Image", "25%", format_probability(image_prob)],
            ["Final Fusion", "100%", format_probability(final_score)],
        ],
        colWidths=[2.2 * inch, 1.4 * inch, 2 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#063b71")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fbff")]),
            ]
        )
    )
    content.extend([summary_table, Spacer(1, 16)])

    content.append(Paragraph("Top 3 Factors Increasing Risk", styles["Heading3"]))
    for _, row in top_pos.iterrows():
        content.append(Paragraph(f"- {safe_text(row['Question'])}", styles["Normal"]))

    content.extend([Spacer(1, 10), Paragraph("Top 3 Factors Reducing Risk", styles["Heading3"])])
    for _, row in top_neg.iterrows():
        content.append(Paragraph(f"- {safe_text(row['Question'])}", styles["Normal"]))

    content.extend(
        [
            Spacer(1, 16),
            Paragraph(
                "Clinical note: This application is an AI-based screening support tool. "
                "It is not a medical diagnosis. Please consult a qualified healthcare "
                "professional for formal developmental assessment and guidance.",
                styles["ClinicalNote"],
            ),
        ]
    )

    doc.build(content)
    buffer.seek(0)
    return buffer


def render_factor_table(title: str, factors: pd.DataFrame) -> None:
    st.markdown(f"#### {title}")
    for _, row in factors.iterrows():
        response = "Yes" if int(row["Input"]) == 1 else "No"
        st.markdown(
            f"- **{row['Question']}**  \n"
            f"  Response: `{response}` | SHAP impact: `{row['SHAP_Value']:+.4f}`"
        )


def render_about_section() -> None:
    with st.sidebar:
        logo_data_uri = get_logo_data_uri()
        logo_markup = (
            f'<img class="brand-logo" src="{logo_data_uri}" alt="Concord Stem Cell logo">'
            if logo_data_uri
            else '<div class="logo-copy"><strong>Concord Stem Cell</strong></div>'
        )
        st.markdown(
            f"""
            <div class="logo-placeholder">
                {logo_markup}
                <div class="logo-copy">
                    <strong>Multimodal Autism Screening</strong>
                    <span>- Concord Stem Cell</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.header("Clinical Model")
        st.markdown(
            """
            This application combines a 23-question M-CHAT behavioral model with a
            MobileNetV2-based image model.

            `0.75 x questionnaire probability + 0.25 x image probability`

            SHAP values highlight the behavioral factors that most influenced the
            questionnaire score.
            """
        )
        st.info(
            "Screening results are decision-support outputs only and should be "
            "reviewed with a qualified clinician."
        )


def render_question(question_number: int) -> str:
    left, right = st.columns([0.72, 0.28], gap="medium")
    with left:
        st.markdown(
            f"""
            <div class="question-row">
                <div class="question-label">Q{question_number}. {safe_text(QUESTIONS[question_number - 1])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        return st.radio(
            f"Q{question_number}",
            options=["Select", "Yes", "No"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"q_{question_number}",
        )


render_about_section()

st.markdown(
    """
    <div class="hero-panel">
        <h1>Multimodal AI Framework for Early Autism Screening</h1>
        <p>Professional clinical intake, behavioral questionnaire scoring, visual analysis, and explainable AI reporting in one streamlined workflow.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "This tool is for early screening support only. It does not diagnose autism spectrum disorder."
)

try:
    questionnaire_model = load_questionnaire_model()
    image_model = load_image_model_resource()
    background_data = load_background_data()
    feature_names = get_feature_names(questionnaire_model, background_data)
    explainer = load_shap_explainer(questionnaire_model)
except Exception as exc:
    st.error(str(exc))
    st.stop()

if len(feature_names) != 23:
    st.error(
        "The questionnaire model must use 23 M-CHAT features. "
        f"The detected feature count is {len(feature_names)}."
    )
    st.stop()

st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Step 1</div><div class="section-title">Patient Profile</div>', unsafe_allow_html=True)
st.markdown('<p class="small-note">Capture the patient details needed for the clinical screening report.</p>', unsafe_allow_html=True)
profile_cols = st.columns([1.2, 0.55, 0.85], gap="medium")
with profile_cols[0]:
    full_name = st.text_input("Full Name", placeholder="Patient full name")
with profile_cols[1]:
    age = st.number_input("Age", min_value=0, max_value=120, value=0, step=1)
with profile_cols[2]:
    mobile = st.text_input("Mobile Number", placeholder="+880...")
address = st.text_area("Residential Address", placeholder="House, road, city, district", height=90)
st.markdown("</div>", unsafe_allow_html=True)

answered_count, progress_value = get_answer_progress()
st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Step 2</div><div class="section-title">M-CHAT Behavioral Questionnaire</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="small-note">The questionnaire captures observed developmental and behavioral signals. '
    'Please answer all 23 items before screening.</p>',
    unsafe_allow_html=True,
)
st.progress(progress_value, text=f"{answered_count}/23 questions completed")

answers_by_question: dict[int, str] = {}
tabs = st.tabs(list(QUESTION_GROUPS.keys()))
for tab, (group_name, question_numbers) in zip(tabs, QUESTION_GROUPS.items()):
    with tab:
        st.caption(f"{group_name} indicators")
        for question_number in question_numbers:
            answers_by_question[question_number] = render_question(question_number)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Step 3</div><div class="section-title">Visual Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="small-note">The image model adds a second modality so the final score is not based on questionnaire responses alone.</p>',
    unsafe_allow_html=True,
)
uploaded_image = st.file_uploader(
    "Upload child image",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    help="The image model contributes 25% of the fusion score and complements the behavioral questionnaire.",
)
if uploaded_image is not None:
    st.markdown('<div class="image-frame">', unsafe_allow_html=True)
    st.image(uploaded_image, caption="Uploaded image prepared for visual model analysis", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Upload a JPG or PNG image to enable multimodal fusion.")
st.markdown("</div>", unsafe_allow_html=True)

submitted = st.button("Run Multimodal Screening", type="primary", use_container_width=True)

if submitted:
    patient_profile = {
        "name": full_name.strip(),
        "age": int(age),
        "mobile": mobile.strip(),
        "address": address.strip(),
    }
    validation_errors = validate_patient_profile(full_name, int(age), mobile, address)
    missing_answers = [idx for idx in range(1, 24) if answers_by_question.get(idx) not in {"Yes", "No"}]

    if validation_errors or missing_answers or uploaded_image is None:
        for error in validation_errors:
            st.error(error)
        if missing_answers:
            st.error(f"Please answer all 23 questionnaire items. Missing: {', '.join(f'Q{idx}' for idx in missing_answers)}.")
        if uploaded_image is None:
            st.error("Please upload an image before running the screening.")
        st.stop()

    answers = [encode_answer(answers_by_question[idx]) for idx in range(1, 24)]
    date_of_screening = screening_timestamp()

    with st.spinner("Processing questionnaire responses, image features, and SHAP explanations..."):
        uploaded_image.seek(0)
        result = fusion_predict(
            questionnaire_model=questionnaire_model,
            image_model=image_model,
            questionnaire_answers=answers,
            image_file=uploaded_image,
            feature_names=feature_names,
        )

        top_positive, top_negative = explain_questionnaire(
            explainer=explainer,
            input_df=result["questionnaire_input"],
            feature_names=feature_names,
        )

        pdf = generate_pdf(
            patient_profile=patient_profile,
            screening_date=date_of_screening,
            result_text=result_label(result["final_pred"]),
            final_score=result["final_score"],
            questionnaire_prob=result["questionnaire_prob"],
            image_prob=result["image_prob"],
            top_pos=top_positive,
            top_neg=top_negative,
        )

    st.toast("Screening completed.")
    st.divider()
    st.markdown('<div class="section-kicker">Clinical Output</div><div class="section-title">Risk Result</div>', unsafe_allow_html=True)

    result_class = "risk-high" if result["final_pred"] == 1 else "risk-low"
    st.markdown(
        f"""
        <div class="risk-box {result_class}">
            <h3>{result_label(result["final_pred"])}</h3>
            <p>Fusion Score: <strong>{format_probability(result["final_score"])}</strong> | Date of Screening: <strong>{safe_text(date_of_screening)}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(3)
    metric_cols[0].metric("Questionnaire Risk", format_probability(result["questionnaire_prob"]))
    metric_cols[1].metric("Image Risk", format_probability(result["image_prob"]))
    metric_cols[2].metric("Fusion Score", format_probability(result["final_score"]))

    st.subheader("Explainable AI Summary")
    explain_cols = st.columns(2, gap="large")
    with explain_cols[0]:
        render_factor_table("Top 3 Factors Increasing Risk", top_positive)
    with explain_cols[1]:
        render_factor_table("Top 3 Factors Reducing Risk", top_negative)

    st.subheader("Clinical Interpretation")
    if result["final_pred"] == 1:
        st.warning(
            "The multimodal model indicates a higher likelihood of autism-related behavioral patterns. "
            "A professional developmental or clinical evaluation is recommended."
        )
    else:
        st.success(
            "The multimodal model suggests a lower risk pattern for the submitted information. "
            "Continue developmental monitoring and seek professional advice if concerns remain."
        )

    st.download_button(
        label="Download PDF Report",
        data=pdf,
        file_name="autism_multimodal_screening_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
