import torch.nn as nn
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

def get_model(num_classes=3):
    model = efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model