import json
import cv2
import torch
import numpy as np

from PIL import Image

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from model import get_model
from preprocessing import test_transform

# =====================================
# CONFIG
# =====================================

IMAGE_PATH = "test.jpg"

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

model = get_model()

model.load_state_dict(
    torch.load(
        "best_rice_model.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

# =====================================
# LOAD IMAGE
# =====================================

image = Image.open(
    IMAGE_PATH
).convert("RGB")

rgb_img = np.array(
    image.resize((128,128))
).astype(np.float32) / 255.0

input_tensor = test_transform(
    image
).unsqueeze(0)

input_tensor = input_tensor.to(DEVICE)

# =====================================
# PREDICTION
# =====================================

with torch.no_grad():

    output = model(input_tensor)

    probs = torch.softmax(
        output,
        dim=1
    )

    confidence, pred = torch.max(
        probs,
        dim=1
    )

print("\nPrediction :", classes[pred.item()])

print(
    "Confidence :",
    f"{confidence.item()*100:.2f}%"
)

# =====================================
# GRAD-CAM
# =====================================

target_layers = [
    model.model.conv_head
]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=input_tensor
)[0]

visualization = show_cam_on_image(
    rgb_img,
    grayscale_cam,
    use_rgb=True
)

cv2.imwrite(
    "gradcam_result.jpg",
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

print("\nGrad-CAM Saved!")
print("File: gradcam_result.jpg")