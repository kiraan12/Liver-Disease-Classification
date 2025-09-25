import streamlit as st
import numpy as np
import joblib
import base64

# Load artifacts
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("liver_model.pkl")
    return scaler, model

scaler, model = load_artifacts()

# Page config
st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Sidebar: Appearance controls
with st.sidebar:
    st.header("Appearance")
    bg_mode = st.radio("Background", ["Gradient", "Image"], index=0)
    custom_css = ""

    if bg_mode == "Gradient":
        color_start = st.color_picker("Start color", "#0f2027")
        color_end = st.color_picker("End color", "#2c5364")
        angle = st.slider("Angle", 0, 360, 135)
        custom_css = f"""
        <style>
        .stApp {{
            background: linear-gradient({angle}deg, {color_start}, {color_end}) fixed;
        }}
        </style>
        """
    else:
        url = st.text_input("Image URL (optional)")
        uploaded = st.file_uploader("Or upload background image", type=["png", "jpg", "jpeg"])
        data_uri = ""
        if uploaded is not None:
            b = uploaded.read()
            b64 = base64.b64encode(b).decode()
            data_uri = f"data:image/png;base64,{b64}"
        image_src = data_uri or url
        if image_src:
            custom_css = f"""
            <style>
            .stApp {{
                background-image: url('{image_src}');
                background-size: cover;
                background-attachment: fixed;
                background-position: center;
            }}
            </style>
            """

    # Accent styling (buttons, headers)
    primary = st.color_picker("Accent color", "#2e7d32")
    custom_css += f"""
    <style>
    .stButton>button {{
        background-color: {primary};
        color: white;
        border: 0;
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }}
    .stButton>button:hover {{
        filter: brightness(0.95);
    }}
    h1, h2, h3, h4 {{
        color: {primary};
    }}
    </style>
    """

st.markdown(custom_css, unsafe_allow_html=True)

st.title("Liver Disease Prediction App")
st.write("Provide patient details to predict liver disease category.")

# Inputs (12 features expected by the model/scaler)
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    albumin = st.number_input("Albumin", min_value=0.0, value=4.0)
    alkaline_phosphatase = st.number_input("Alkaline Phosphatase", min_value=0.0, value=70.0)
    alanine_aminotransferase = st.number_input("Alanine Aminotransferase", min_value=0.0, value=25.0)
    aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase", min_value=0.0, value=25.0)
    bilirubin = st.number_input("Bilirubin", min_value=0.0, value=1.0)
with col2:
    gender = st.selectbox("Sex", ["Male", "Female"], index=0)
    cholinesterase = st.number_input("Cholinesterase", min_value=0.0, value=8.0)
    cholesterol = st.number_input("Cholesterol", min_value=0.0, value=4.5)
    creatinina = st.number_input("Creatinine", min_value=0.0, value=80.0)
    gamma_glutamyl_transferase = st.number_input("Gamma Glutamyl Transferase", min_value=0.0, value=40.0)
    protein = st.number_input("Protein", min_value=0.0, value=70.0)

# Map sex to numeric per training encoding (m->1, f->0 assumed)
sex = 1 if gender.lower() == "male" else 0

# Arrange in the exact order used during training
input_array = np.array([[
    age,
    sex,
    albumin,
    alkaline_phosphatase,
    alanine_aminotransferase,
    aspartate_aminotransferase,
    bilirubin,
    cholinesterase,
    cholesterol,
    creatinina,
    gamma_glutamyl_transferase,
    protein
]])

if st.button("Predict"):
    try:
        input_scaled = scaler.transform(input_array)
        pred = model.predict(input_scaled)[0]
        # Map numeric label back to category based on notebook usage
        category_map = {0: 'cirrhosis', 1: 'fibrosis', 2: 'hepatitis', 3: 'no_disease', 4: 'suspect_disease'}
        predicted_label = category_map.get(int(pred), 'Unknown')

        if predicted_label == 'no_disease':
            st.success("Prediction: No disease detected")
        else:
            st.error(f"Prediction: {predicted_label}")
    except Exception as e:
        st.exception(e)


