import os
from PIL import Image
from torch.utils.data import Dataset

LABEL_MAP = {
    "nv": 0, "bkl": 0, "df": 0, "vasc": 0,
    "bcc": 1, "akiec": 1,
    "mel": 2,
}

CLASS_NAMES = ["Benign", "Non-melanoma", "Melanoma"]

class SkinDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.img_dir, row["image_id"] + ".jpg")
        image = Image.open(path).convert("RGB")
        label = LABEL_MAP[row["dx"]]

        if self.transform:
            image = self.transform(image)

        return image, label