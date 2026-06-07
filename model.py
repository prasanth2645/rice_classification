import torch
import torch.nn as nn
import timm

# =====================================
# RICE CLASSIFIER MODEL
# =====================================

class RiceClassifier(nn.Module):

    def __init__(self, num_classes=5):

        super(RiceClassifier, self).__init__()

        # Load pretrained EfficientNet-B0
        self.model = timm.create_model(
            "efficientnet_b0",
            pretrained=True
        )

        # Replace final layer
        in_features = self.model.classifier.in_features

        self.model.classifier = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):

        return self.model(x)


# =====================================
# MODEL FUNCTION
# =====================================

def get_model():

    return RiceClassifier(num_classes=5)


# =====================================
# TEST
# =====================================

if __name__ == "__main__":

    model = get_model()

    print(model)

    dummy = torch.randn(
        1,
        3,
        128,
        128
    )

    output = model(dummy)

    print("\nOutput Shape:", output.shape)