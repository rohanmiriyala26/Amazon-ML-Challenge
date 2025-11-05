"""
train_with_images_improved.py
Performance-boosted multimodal pipeline for Smart Product Pricing Challenge

Features:
- Text: SBERT ('all-MiniLM-L6-v2') or TF-IDF (configurable via --text_method)
- Numeric: quantity/size extraction from catalog_content
- Images: ResNet50 2048-d embeddings, cached per file (optional via --use_images)
- Image normalization with StandardScaler
- Log1p transform on target price for stable regression
- LightGBM regressor with early stopping
- Robust to missing images (fills zeros)
- Saves model and artifacts to models/

Usage (examples):
python src/train_with_images_improved.py --text_method sbert --use_images True
python src/train_with_images_improved.py --text_method tfidf --use_images False

Requirements:
pip install sentence-transformers torch torchvision lightgbm scikit-learn pandas numpy pillow tqdm joblib requests
"""

import os
import re
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import lightgbm as lgb

# image libs
from PIL import Image
import torch
from torchvision import models, transforms

# sentence transformer
# import lazily when needed to avoid heavy startup cost if TF-IDF is used
# from sentence_transformers import SentenceTransformer

# ---------- Helpers ----------

def clean_text(text):
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\.\-\/ ]+', ' ', text)  # keep dots, slashes for units like 1.5/2.0 etc.
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_quantity(text):
    """
    Heuristic extractor for quantity / pack / size.
    Returns a numeric feature roughly in base units:
    - returns ml/grams or numeric count if found (e.g., 500 ml -> 500, 2 pack -> 2)
    """
    if not isinstance(text, str) or text.strip() == "":
        return 0.0

    t = text.lower()
    # common electronic sizes (tb, gb) and weights
    patterns = [
        (r'([0-9]+(?:\.[0-9]+)?)\s*(tb|tb\.)', lambda v,u: float(v) * 1024),  # TB -> GB
        (r'([0-9]+(?:\.[0-9]+)?)\s*(gb|gb\.)', lambda v,u: float(v)),  # GB
        (r'([0-9]+(?:\.[0-9]+)?)\s*(mb|mb\.)', lambda v,u: float(v) / 1024),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(kg|kg\.)', lambda v,u: float(v) * 1000),  # kg -> g
        (r'([0-9]+(?:\.[0-9]+)?)\s*(g|gm|gr|grams?)', lambda v,u: float(v)),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(l|ltr|litre|litres)', lambda v,u: float(v) * 1000),  # L -> ml
        (r'([0-9]+(?:\.[0-9]+)?)\s*(ml|ml\.)', lambda v,u: float(v)),
        (r'pack of\s*([0-9]+)', lambda v,u: float(v)),
        (r'([0-9]+)\s*(pack|packs|pcs|pieces)', lambda v,u: float(v)),
        (r'([0-9]+)\s*x\s*([0-9]+)', lambda v,u: float(v) * float(u)),  # e.g., 6 x 250
    ]
    for pat, fn in patterns:
        m = re.search(pat, t)
        if m:
            groups = m.groups()
            try:
                if len(groups) == 2 and groups[1] is not None and groups[1].isalpha():
                    return float(fn(groups[0], groups[1]))
                elif len(groups) >= 1:
                    # call with available groups (some lambdas expect one or two args)
                    return float(fn(*groups))
            except Exception:
                pass

    # fallback: single number (could be quantity)
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)', t)
    if m:
        return float(m.group(1))
    return 0.0

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom[denom == 0] = 1e-6
    return np.mean(np.abs(y_true - y_pred) / denom) * 100.0

# ---------- Image featurizer ----------

class ImageFeaturizer:
    def __init__(self, device=None):
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _load_model(self):
        if self.model is None:
            m = models.resnet50(pretrained=True)
            m.fc = torch.nn.Identity()
            m.to(self.device)
            m.eval()
            self.model = m

    def extract_single(self, image_path):
        if not isinstance(image_path, str) or image_path == "" or not os.path.exists(image_path):
            return np.zeros(2048, dtype=np.float32)
        try:
            img = Image.open(image_path).convert('RGB')
        except Exception:
            return np.zeros(2048, dtype=np.float32)
        x = self.transform(img).unsqueeze(0).to(self.device)
        self._load_model()
        with torch.no_grad():
            feat = self.model(x).cpu().numpy().reshape(-1)
        return feat

    def extract_batch(self, image_paths, cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
        feats = []
        for p in tqdm(image_paths, desc="Extracting image features", total=len(image_paths)):
            fname = Path(p).name if isinstance(p, str) and p != "" else "missing"
            cache_file = os.path.join(cache_dir, fname + ".npy")
            if os.path.exists(cache_file):
                f = np.load(cache_file)
            else:
                f = self.extract_single(p)
                try:
                    np.save(cache_file, f)
                except Exception:
                    pass
            feats.append(f)
        return np.vstack(feats)

# ---------- Main pipeline ----------

def main(args):
    DATA_DIR = args.data_dir
    IMAGE_DIR = args.image_dir
    MODEL_DIR = args.model_dir
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    print("Loading data...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    print("Cleaning text and extracting quantity feature...")
    train_df["clean_text"] = train_df["catalog_content"].apply(clean_text)
    test_df["clean_text"] = test_df["catalog_content"].apply(clean_text)

    train_df["quantity_feat"] = train_df["catalog_content"].apply(extract_quantity)
    test_df["quantity_feat"]  = test_df["catalog_content"].apply(extract_quantity)

    # ---------- Text features ----------
    if args.text_method == "sbert":
        print("Using SBERT embeddings (all-MiniLM-L6-v2). This may require GPU and some RAM...")
        from sentence_transformers import SentenceTransformer
        sbert = SentenceTransformer('all-MiniLM-L6-v2')
        X_text_train = sbert.encode(train_df["clean_text"].tolist(), show_progress_bar=True, batch_size=128)
        X_text_test  = sbert.encode(test_df["clean_text"].tolist(), show_progress_bar=True, batch_size=128)
        # Save info to reload later (we will save the model name)
        joblib.dump({'method':'sbert','model_name':'all-MiniLM-L6-v2'}, os.path.join(MODEL_DIR, "text_featurizer_info.joblib"))
    else:
        print("Using TF-IDF features (fast baseline)...")
        tfidf = TfidfVectorizer(max_features=args.tfidf_max_features)
        X_text_train = tfidf.fit_transform(train_df["clean_text"].tolist()).toarray()
        X_text_test  = tfidf.transform(test_df["clean_text"].tolist()).toarray()
        joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf.joblib"))

    # ---------- Image features (optional) ----------
    if args.use_images:
        print("Preparing image paths...")
        train_img_dir = os.path.join(IMAGE_DIR, "train")
        test_img_dir  = os.path.join(IMAGE_DIR, "test")

        # build local file paths; if missing, will be handled by featurizer (returns zeros)
        train_paths = [os.path.join(train_img_dir, Path(x).name) if isinstance(x, str) and x.strip() != "" else "" for x in train_df["image_link"].fillna("")]
        test_paths  = [os.path.join(test_img_dir, Path(x).name) if isinstance(x, str) and x.strip() != "" else "" for x in test_df["image_link"].fillna("")]

        print("Extracting image embeddings with ResNet50 (cached)...")
        img_feats_dir_train = os.path.join(IMAGE_DIR, "feat_cache_train")
        img_feats_dir_test  = os.path.join(IMAGE_DIR, "feat_cache_test")
        featurizer = ImageFeaturizer(device=args.device)
        X_img_train = featurizer.extract_batch(train_paths, img_feats_dir_train)
        X_img_test  = featurizer.extract_batch(test_paths, img_feats_dir_test)

        # Normalize image features
        print("Scaling image features...")
        img_scaler = StandardScaler()
        X_img_train = img_scaler.fit_transform(X_img_train)
        X_img_test  = img_scaler.transform(X_img_test)
        joblib.dump(img_scaler, os.path.join(MODEL_DIR, "img_scaler.joblib"))
    else:
        print("Skipping images. Using zeros for image features.")
        # provide zeros shaped to keep dimension consistent
        X_img_train = np.zeros((len(train_df), args.zero_img_dim), dtype=np.float32)
        X_img_test  = np.zeros((len(test_df), args.zero_img_dim), dtype=np.float32)

    # ---------- Numeric features ----------
    X_qty_train = train_df[["quantity_feat"]].values.astype(np.float32)
    X_qty_test  = test_df[["quantity_feat"]].values.astype(np.float32)

    qty_scaler = StandardScaler()
    X_qty_train = qty_scaler.fit_transform(X_qty_train)
    X_qty_test  = qty_scaler.transform(X_qty_test)
    joblib.dump(qty_scaler, os.path.join(MODEL_DIR, "qty_scaler.joblib"))

    # ---------- Combine features ----------
    print("Combining features...")
    # ensure arrays
    X_text_train = np.array(X_text_train, dtype=np.float32)
    X_text_test  = np.array(X_text_test, dtype=np.float32)

    X_train = np.hstack([X_text_train, X_img_train, X_qty_train])
    X_test  = np.hstack([X_text_test,  X_img_test,  X_qty_test])

    print("Shape X_train:", X_train.shape, "X_test:", X_test.shape)

    # ---------- Target transform ----------
    y = train_df["price"].values.astype(np.float32)
    # log1p transform for stability
    y_log = np.log1p(y)

    # ---------- Train/validation split ----------
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_log, test_size=args.val_size, random_state=42)
    print("Train shape:", X_tr.shape, "Val shape:", X_val.shape)

    # ---------- LightGBM training ----------
    print("Training LightGBM...")
    lgb_params = {
        'objective': 'regression',
        'boosting_type': 'gbdt',
        'num_leaves': args.num_leaves,
        'learning_rate': args.learning_rate,
        'n_jobs': -1,
        'verbose': -1
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    evals_result = {}
    gbm = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=args.num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=['train','valid']
    )
    print(evals_result)
    # ---------- Validation metrics (inverse transform predictions) ----------
    val_pred_log = gbm.predict(X_val, num_iteration=gbm.best_iteration)
    val_pred = np.expm1(val_pred_log)
    y_val_true = np.expm1(y_val)

    print("Validation MAE:", mean_absolute_error(y_val_true, val_pred))
    print("Validation SMAPE:", smape(y_val_true, val_pred))

    # ---------- Retrain on full train set (optional) ----------
    if args.retrain_full:
        print("Retraining on full training data for final model...")
        dfull = lgb.Dataset(X_train, label=y_log)
        gbm = lgb.train(
            lgb_params,
            dfull,
            num_boost_round=gbm.best_iteration or args.num_boost_round,
            valid_sets=[dfull]
        )

    # ---------- Save artifacts ----------
    print("Saving model and artifacts...")
    joblib.dump(gbm, os.path.join(MODEL_DIR, "lgb_model.joblib"))
    # text featurizer metadata saved earlier: tfidf or sbert info
    if args.text_method == "sbert":
        # save a small marker so inference can re-create SBERT by name
        joblib.dump({'method':'sbert','model_name':'all-MiniLM-L6-v2'}, os.path.join(MODEL_DIR, "text_featurizer_info.joblib"))
    else:
        joblib.dump({'method':'tfidf','max_features':args.tfidf_max_features}, os.path.join(MODEL_DIR, "text_featurizer_info.joblib"))

    # ---------- Predict on test set and save submission ----------
    print("Predicting on test set...")
    test_pred_log = gbm.predict(X_test, num_iteration=gbm.best_iteration)
    test_pred = np.expm1(test_pred_log)
    test_pred = np.maximum(test_pred, 0.01)

    out_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': test_pred})
    out_path = os.path.join(DATA_DIR, "test_out.csv")
    out_df.to_csv(out_path, index=False)
    print("Saved submission to", out_path)
    print("Done.")

# ---------- CLI ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='dataset')
    parser.add_argument('--image_dir', type=str, default='images')
    parser.add_argument('--model_dir', type=str, default='models')
    parser.add_argument('--text_method', type=str, choices=['tfidf','sbert'], default='sbert',
                        help='Text featurizer: sbert (better) or tfidf (faster)')
    parser.add_argument('--use_images', type=lambda x: (str(x).lower() == 'true'), default=True,
                        help='Whether to use image features (set False to skip images)')
    parser.add_argument('--device', type=str, default=None, help='Torch device (e.g., cuda or cpu). Defaults auto.')
    parser.add_argument('--tfidf_max_features', type=int, default=5000)
    parser.add_argument('--zero_img_dim', type=int, default=2048,
                        help='If images disabled, placeholder dim to keep shapes consistent')
    parser.add_argument('--val_size', type=float, default=0.1)
    parser.add_argument('--num_leaves', type=int, default=128)
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--num_boost_round', type=int, default=2000)
    parser.add_argument('--early_stopping_rounds', type=int, default=50)
    parser.add_argument('--retrain_full', type=lambda x: (str(x).lower() == 'true'), default=True,
                        help='Retrain on full dataset after validation for best final model')
    parser.add_argument('--verbose_eval', type=int, default=50)
    args = parser.parse_args()
    main(args)
