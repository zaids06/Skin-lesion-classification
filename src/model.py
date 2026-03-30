import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights

def get_model(num_classes=3):
    model = densenet121(weights=DenseNet121_Weights.DEFAULT)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model