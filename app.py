import json
import torch
import streamlit as st

from PIL import Image

from model import get_model
from preprocessing import test_transform

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Rice Variety Classification",
    page_icon="🌾",
    layout="centered"
)

# =====================================
# DEVICE
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================
# LOAD CLASSES
# =====================================

with open("classes.json", "r") as f:
    classes = json.load(f)

# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():

    model = get_model()

    model.load_state_dict(
        torch.load(
            "best_rice_model.pth",
            map_location=DEVICE
        )
    )

    model.to(DEVICE)

    model.eval()

    return model

model = load_model()

# =====================================
# TITLE
# =====================================

st.title("🌾 Rice Variety Classification")

st.write(
    "Upload a rice grain image and predict its variety using EfficientNet-B0."
)

# =====================================
# FILE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload Rice Image",
    type=["jpg", "jpeg", "png"]
)

# =====================================
# PREDICTION
# =====================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image_tensor = test_transform(
        image
    ).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = classes[
        prediction.item()
    ]

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.info(
        f"Confidence: {confidence.item()*100:.2f}%"
    )

    st.subheader("Class Probabilities")

    for i, prob in enumerate(
        probabilities[0]
    ):

        st.write(
            f"{classes[i]} : "
            f"{prob.item()*100:.2f}%"
        )

        st.progress(
            float(prob.item())
        )