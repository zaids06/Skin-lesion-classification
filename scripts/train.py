import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import torch, pandas as pd, numpy as np, pickle
from torch import nn
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.dataset import SkinDataset, LABEL_MAP
from src.model import get_model

device = "cuda" if torch.cuda.is_available() else "cpu"

train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2,0.2,0.2),
    transforms.ToTensor()
])

val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

df = pd.read_csv("data/raw/metadata/HAM10000_metadata.csv")
df = df[df["dx"].isin(LABEL_MAP.keys())]

train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["dx"])

train_loader = DataLoader(SkinDataset(train_df,"data/raw/images",train_tf),32,True)
val_loader = DataLoader(SkinDataset(val_df,"data/raw/images",val_tf),32)

labels = df["dx"].map(LABEL_MAP).values

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)

weights = torch.tensor(weights, dtype=torch.float).to(device)

model = get_model().to(device)

criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

train_losses, val_losses, val_accs = [], [], []

for epoch in range(20):
    model.train()
    tloss = 0

    for x,y in train_loader:
        x,y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out,y)
        loss.backward()
        optimizer.step()

        tloss += loss.item()

    train_loss = tloss/len(train_loader)
    train_losses.append(train_loss)

    model.eval()
    vloss, correct, total = 0,0,0

    with torch.no_grad():
        for x,y in val_loader:
            x,y = x.to(device), y.to(device)
            out = model(x)

            loss = criterion(out,y)
            vloss += loss.item()

            pred = out.argmax(1)
            correct += (pred==y).sum().item()
            total += y.size(0)

    val_loss = vloss/len(val_loader)
    acc = correct/total

    val_losses.append(val_loss)
    val_accs.append(acc)

    print(f"Epoch {epoch+1} | Acc {acc:.4f}")

    torch.save(model.state_dict(),"models/best.pth")

# save metrics
with open("models/metrics.pkl","wb") as f:
    pickle.dump({
        "train_loss":train_losses,
        "val_loss":val_losses,
        "val_acc":val_accs
    },f)