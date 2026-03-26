import kagglehub
import shutil
import os

# Download dataset
path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")

print("Dataset downloaded to:", path)

# Project folders
images_dir = "data/raw/images"
metadata_dir = "data/raw/metadata"

os.makedirs(images_dir, exist_ok=True)
os.makedirs(metadata_dir, exist_ok=True)

# Copy metadata
shutil.copy(
    os.path.join(path, "HAM10000_metadata.csv"),
    os.path.join(metadata_dir, "HAM10000_metadata.csv")
)

# Copy images
for folder in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
    folder_path = os.path.join(path, folder)

    for file in os.listdir(folder_path):
        shutil.copy(
            os.path.join(folder_path, file),
            os.path.join(images_dir, file)
        )

print("Dataset prepared successfully.")