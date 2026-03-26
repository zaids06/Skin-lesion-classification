# Skin Lesion Classification using Deep Learning

## Overview
This project implements a deep learning-based skin lesion classification system using DenseNet121 on the HAM10000 dataset.

## Features
- Multiclass classification (7 classes)
- Class imbalance handling (class-weighted loss)
- Evaluation (accuracy, precision, recall, F1-score)
- Streamlit web app
- Grad-CAM explainability
- Clinical recommendation system

## Model Performance
- Accuracy: ~83–85%
- Melanoma Recall: ~77%

## Tech Stack
- PyTorch
- Streamlit
- OpenCV
- Scikit-learn

## Run Instructions

### Train
```bash
python -m scripts.train
