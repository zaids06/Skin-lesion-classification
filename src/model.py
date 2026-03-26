import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=7):
    model = models.densenet121(pretrained=True)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model