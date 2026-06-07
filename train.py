import json
import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from torchvision import datasets
from torch.utils.data import DataLoader, random_split

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from preprocessing import train_transform
from model import get_model

# =====================================
# CONFIGURATION
# =====================================

DATA_DIR = r"C:\prasanth\Rice_Image_Dataset"

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# =====================================
# LOAD DATASET
# =====================================

dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=train_transform
)

print("\nClasses Found:")
print(dataset.classes)

# Save class names
with open("classes.json", "w") as f:
    json.dump(dataset.classes, f)

# =====================================
# TRAIN / VALIDATION SPLIT
# =====================================

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nDataset Statistics")
print("=" * 50)
print("Total Images      :", len(dataset))
print("Training Images   :", len(train_dataset))
print("Validation Images :", len(val_dataset))

# =====================================
# MODEL
# =====================================

model = get_model().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_acc = 0

# =====================================
# TRAINING
# =====================================

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print("=" * 60)

    model.train()

    running_loss = 0
    train_correct = 0
    train_total = 0

    train_bar = tqdm(
        train_loader,
        desc=f"Training Epoch {epoch+1}"
    )

    for images, labels in train_bar:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()

        train_acc = (
            100 * train_correct / train_total
        )

        train_bar.set_postfix(
            Loss=f"{loss.item():.4f}",
            Acc=f"{train_acc:.2f}%"
        )

    # =====================================
    # VALIDATION
    # =====================================

    model.eval()

    val_correct = 0
    val_total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = outputs.max(1)

            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predicted.cpu().numpy()
            )

    val_acc = (
        100 * val_correct / val_total
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted"
    )

    print("\nEpoch Results")
    print("=" * 50)

    print(f"Train Accuracy : {train_acc:.2f}%")
    print(f"Validation Acc : {val_acc:.2f}%")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"F1 Score       : {f1:.4f}")

    if val_acc > best_acc:

        best_acc = val_acc

        torch.save(
            model.state_dict(),
            "best_rice_model.pth"
        )

        print("\nBest Model Saved!")

# =====================================
# SAVE METRICS
# =====================================

metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

metrics_df.to_csv(
    "evaluation_metrics.csv",
    index=False
)

# =====================================
# SAVE CLASSIFICATION REPORT
# =====================================

report = classification_report(
    all_labels,
    all_predictions,
    target_names=dataset.classes
)

with open(
    "classification_report.txt",
    "w"
) as f:

    f.write(report)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=dataset.classes,
    yticklabels=dataset.classes
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Rice Classification Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nFiles Generated Successfully")
print("best_rice_model.pth")
print("classes.json")
print("evaluation_metrics.csv")
print("classification_report.txt")
print("confusion_matrix.png")

print("\nTraining Complete")
print(f"Best Validation Accuracy: {best_acc:.2f}%")