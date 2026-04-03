import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from lime import lime_image
from skimage.segmentation import mark_boundaries

from src.model import get_model

device = "cuda" if torch.cuda.is_available() else "cpu"

# MODEL
model = get_model(num_classes=3)
model.load_state_dict(torch.load("models/best.pth", map_location=device))
model.to(device)
model.eval()

# IMAGE
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

img_path = "data/raw/images/ISIC_0030001.jpg"
img = Image.open(img_path).convert("RGB")
img_np = np.array(img.resize((224,224)))

# PREDICTION FUNCTION
def predict_fn(images):
    images = torch.tensor(images).permute(0,3,1,2).float().to(device)
    outputs = torch.softmax(model(images), dim=1)
    return outputs.detach().cpu().numpy()

explainer = lime_image.LimeImageExplainer()

explanation = explainer.explain_instance(
    img_np,
    predict_fn,
    top_labels=1,
    num_samples=1000
)

temp, mask = explanation.get_image_and_mask(
    explanation.top_labels[0],
    positive_only=True,
    num_features=5
)

lime_img = mark_boundaries(temp, mask)

# PLOT
plt.imshow(lime_img)
plt.title("LIME Explanation")
plt.axis("off")

plt.figtext(
    0.5, -0.1,
    "LIME highlights important superpixels influencing the prediction, providing local interpretability.",
    ha="center", wrap=True
)

plt.savefig("models/lime.png", bbox_inches="tight")
plt.show()