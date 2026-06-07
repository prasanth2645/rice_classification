import json
import torch

from PIL import Image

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

print("Model Loaded Successfully")

# =====================================
# LOAD IMAGE
# =====================================

image = Image.open(
    IMAGE_PATH
).convert("RGB")

image_tensor = test_transform(image)

image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(DEVICE)

# =====================================
# PREDICTION
# =====================================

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

print("\nPrediction Result")
print("=" * 40)

print(
    "Rice Variety :",
    predicted_class
)

print(
    "Confidence   :",
    f"{confidence.item()*100:.2f}%"
)

print("\nAll Class Probabilities")

for i, prob in enumerate(
    probabilities[0]
):

    print(
        f"{classes[i]} : "
        f"{prob.item()*100:.2f}%"
    )