import os
from PIL import Image
from torch.utils.data import Dataset

LABEL_MAP_3CLASS = {
    "nv": 0,
    "bkl": 0,
    "df": 0,
    "vasc": 0,
    "bcc": 1,
    "akiec": 1,
    "mel": 2,
}

CLASS_NAMES_3 = ["Benign", "Non-melanoma", "Melanoma"]

class SkinDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.img_dir = img_dir
        self.transform = transform

        # keep only supported labels
        self.df = self.df[self.df["dx"].isin(LABEL_MAP_3CLASS.keys())].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_id"] + ".jpg")
        image = Image.open(img_path).convert("RGB")
        label = LABEL_MAP_3CLASS[row["dx"]]

        if self.transform:
            image = self.transform(image)

        return image, label