"""
Smart Product Pricing Challenge 2025
------------------------------------
Full Multimodal Training (Text + Image)
File: train_with_images.py
License: MIT (competition compliant)

This script:
1. Loads train/test data
2. Extracts features from catalog text (TF-IDF)
3. Downloads and extracts features from images (ResNet50)
4. Trains a LightGBM regressor
5. Predicts on test.csv and saves test_out.csv
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
from PIL import Image
import torch
from torchvision import models, transforms

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9 ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom[denom == 0] = 1e-6
    return np.mean(np.abs(y_true - y_pred) / denom) * 100


class ImageFeaturizer:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _load_model(self):
        if self.model is None:
            model = models.resnet50(pretrained=True)
            model.fc = torch.nn.Identity()
            model.to(self.device)
            model.eval()
            self.model = model

    def extract_single(self, image_path):
        try:
            img = Image.open(image_path).convert('RGB')
        except Exception:
            return np.zeros(2048)
        x = self.transform(img).unsqueeze(0).to(self.device)
        self._load_model()
        with torch.no_grad():
            feat = self.model(x).cpu().numpy().reshape(-1)
        return feat

    def extract_batch(self, image_paths, cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
        features = []
        for p in tqdm(image_paths, desc="Extracting image features"):
            cache_file = os.path.join(cache_dir, Path(p).name + ".npy")
            if os.path.exists(cache_file):
                f = np.load(cache_file)
            else:
                f = self.extract_single(p)
                np.save(cache_file, f)
            features.append(f)
        return np.vstack(features)


def train_and_predict(data_dir='dataset', image_dir='images', model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    print("Loading data...")
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))

    train['clean_text'] = train['catalog_content'].apply(clean_text)
    test['clean_text'] = test['catalog_content'].apply(clean_text)

    print("Extracting text features...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_text_train = tfidf.fit_transform(train['clean_text']).toarray()
    X_text_test = tfidf.transform(test['clean_text']).toarray()

    train_img_dir = os.path.join(image_dir, 'train')
    test_img_dir = os.path.join(image_dir, 'test')
    
    print("Extracting image features (ResNet50)...")
    featurizer = ImageFeaturizer()
    train_paths = [os.path.join(train_img_dir, Path(u).name) for u in train['image_link']]
    test_paths = [os.path.join(test_img_dir, Path(u).name) for u in test['image_link']]

    X_img_train = featurizer.extract_batch(train_paths, os.path.join(image_dir, 'cache_train'))
    X_img_test = featurizer.extract_batch(test_paths, os.path.join(image_dir, 'cache_test'))

    X_train = np.hstack([X_text_train, X_img_train])
    X_test = np.hstack([X_text_test, X_img_test])
    y_train = train['price'].values

    print("Training LightGBM...")
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=128,
        n_jobs=-1
    )
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              eval_metric='l1')

    preds_val = model.predict(X_val)
    print(f"Validation MAE: {mean_absolute_error(y_val, preds_val):.4f}")
    print(f"Validation SMAPE: {smape(y_val, preds_val):.2f}%")

    joblib.dump(model, os.path.join(model_dir, 'lgb_model.joblib'))
    joblib.dump(tfidf, os.path.join(model_dir, 'tfidf.joblib'))

    print("Predicting test set...")
    preds = model.predict(X_test)
    preds = np.maximum(preds, 0.01)

    out = pd.DataFrame({'sample_id': test['sample_id'], 'price': preds})
    out.to_csv(os.path.join(data_dir, 'test_out.csv'), index=False)
    print("Submission file saved as dataset/test_out.csv")


if __name__ == "__main__":
    train_and_predict()
