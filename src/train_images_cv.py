# src/train_improved_cv.py
"""
Improved training pipeline with feature engineering + KFold CV ensemble.
Produces dataset/test_out.csv and saves model artifacts in models/.
"""

import os
import re
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

import lightgbm as lgb

from PIL import Image
import torch
from torchvision import models, transforms

# ---------- Helpers ----------

def clean_text(text):
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\.\-\/ ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_quantity(text):
    if not isinstance(text, str) or text.strip() == "":
        return 0.0
    t = text.lower()
    patterns = [
        (r'([0-9]+(?:\.[0-9]+)?)\s*(tb|tb\.)', lambda v,u: float(v) * 1024),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(gb|gb\.)', lambda v,u: float(v)),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(kg|kg\.)', lambda v,u: float(v) * 1000),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(g|gm|gr|grams?)', lambda v,u: float(v)),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(l|ltr|litre|litres)', lambda v,u: float(v) * 1000),
        (r'([0-9]+(?:\.[0-9]+)?)\s*(ml|ml\.)', lambda v,u: float(v)),
        (r'pack of\s*([0-9]+)', lambda v,u: float(v)),
        (r'([0-9]+)\s*(pack|packs|pcs|pieces)', lambda v,u: float(v)),
        (r'([0-9]+)\s*x\s*([0-9]+)', lambda v,u: float(v) * float(u)),
    ]
    for pat, fn in patterns:
        m = re.search(pat, t)
        if m:
            groups = m.groups()
            try:
                if len(groups) == 2 and groups[1] is not None and isinstance(groups[1], str) and groups[1].isalpha():
                    return float(fn(groups[0], groups[1]))
                else:
                    return float(fn(*groups))
            except Exception:
                pass
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)', t)
    if m:
        return float(m.group(1))
    return 0.0

def extract_brand(catalog_text):
    """Heuristic: take first token before common separators; fallback to 'unknown'"""
    if not isinstance(catalog_text, str) or catalog_text.strip() == "":
        return 'unknown'
    text = catalog_text.strip()
    # Split by - , | / :
    parts = re.split(r'[-|,/:\n]', text)
    first = parts[0].strip()
    # Only keep the first word as brand candidate
    first_word = first.split()[0] if len(first.split())>0 else first
    # Filter very short tokens
    if len(first_word) <= 1 or re.search(r'\d', first_word):
        return 'unknown'
    return first_word.lower()

def text_stats(text):
    if not isinstance(text, str):
        return {
            'chars': 0, 'words': 0, 'digits': 0, 'upper_ratio': 0.0
        }
    chars = len(text)
    words = len(text.split())
    digits = len(re.findall(r'\d', text))
    uppers = sum(1 for c in text if c.isupper())
    upper_ratio = uppers / chars if chars>0 else 0.0
    return {'chars': chars, 'words': words, 'digits': digits, 'upper_ratio': upper_ratio}

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom[denom==0] = 1e-6
    return np.mean(np.abs(y_true - y_pred) / denom) * 100.0

# ---------- Image featurizer (same as before) ----------

class ImageFeaturizer:
    def __init__(self, device=None):
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    def _load_model(self):
        if self.model is None:
            m = models.resnet50(pretrained=True)
            m.fc = torch.nn.Identity()
            m.to(self.device)
            m.eval()
            self.model = m
    def extract_single(self, image_path):
        if not isinstance(image_path, str) or image_path=="" or not os.path.exists(image_path):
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
            fname = Path(p).name if isinstance(p,str) and p!="" else "missing"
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

# ---------- Target encoding (KFold safe) ----------

def target_encode_kfold(train_series, target, n_splits=5, seed=42, smoothing=10):
    """Return out-of-fold encoding for train_series and global mapping for test application.
       smoothing: larger -> more shrinkage toward global mean.
    """
    tr = train_series.values
    oof = np.zeros(len(tr))
    global_mean = target.mean()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, val_idx in kf.split(tr):
        grp = {}
        # compute aggregated stats on TR fold
        tmp_series = pd.Series(tr[tr_idx])
        tmp_target = pd.Series(target[tr_idx])
        agg = pd.concat([tmp_series, tmp_target], axis=1)
        agg.columns = ['key','y']
        stats = agg.groupby('key')['y'].agg(['mean','count'])
        # smoothing
        smooth = (stats['count'] * stats['mean'] + smoothing * global_mean) / (stats['count'] + smoothing)
        mapping = smooth.to_dict()
        # apply to val_idx
        for i in val_idx:
            key = tr[i]
            oof[i] = mapping.get(key, global_mean)
    # final mapping on full data for test usage
    df_all = pd.concat([pd.Series(tr, name='key'), pd.Series(target, name='y')], axis=1)
    stats_all = df_all.groupby('key')['y'].agg(['mean','count'])
    smooth_all = (stats_all['count'] * stats_all['mean'] + smoothing * global_mean) / (stats_all['count'] + smoothing)
    final_map = smooth_all.to_dict()
    return oof, final_map, global_mean

# ---------- Main training ----------

def main(args):
    DATA_DIR = args.data_dir
    IMAGE_DIR = args.image_dir
    MODEL_DIR = args.model_dir
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading data...")
    train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    # basic cleaning
    train['clean_text'] = train['catalog_content'].apply(clean_text)
    test['clean_text'] = test['catalog_content'].apply(clean_text)

    # text stats
    print("Extracting text statistics...")
    for df in [train, test]:
        df['title_chars'] = df['catalog_content'].fillna('').apply(lambda x: len(str(x)))
        df['title_words'] = df['catalog_content'].fillna('').apply(lambda x: len(str(x).split()))
        df['title_digits'] = df['catalog_content'].fillna('').apply(lambda x: len(re.findall(r'\\d', str(x))))
        df['has_currency'] = df['catalog_content'].fillna('').apply(lambda x: 1 if re.search(r'[₹$€£]', str(x)) else 0)

    # quantity feature
    train['quantity_feat'] = train['catalog_content'].apply(extract_quantity)
    test['quantity_feat']  = test['catalog_content'].apply(extract_quantity)

    # brand feature extraction (heuristic)
    train['brand'] = train['catalog_content'].apply(extract_brand)
    test['brand']  = test['catalog_content'].apply(extract_brand)

    # target (log)
    y = train['price'].values.astype(np.float32)
    y_log = np.log1p(y)

    # target encode brand with KFold
    print("Target-encoding brand (KFold)...")
    oof_brand, brand_map, brand_global = target_encode_kfold(train['brand'], y_log, n_splits=args.n_splits, seed=args.seed, smoothing=args.te_smoothing)
    train['brand_te'] = oof_brand
    # apply mapping to test (with fallback to global)
    test['brand_te'] = test['brand'].map(brand_map).fillna(brand_global).astype(np.float32)

    # text featurization (SBERT or TF-IDF)
    if args.text_method == 'sbert':
        print("Encoding text with SBERT...")
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer('all-MiniLM-L6-v2')
        X_text_train = st.encode(train['clean_text'].tolist(), show_progress_bar=True, batch_size=128)
        X_text_test  = st.encode(test['clean_text'].tolist(), show_progress_bar=True, batch_size=128)
        joblib.dump({'method':'sbert','model_name':'all-MiniLM-L6-v2'}, os.path.join(MODEL_DIR, 'text_info.joblib'))
    else:
        print("Encoding text with TF-IDF...")
        tfidf = TfidfVectorizer(max_features=args.tfidf_max_features)
        X_text_train = tfidf.fit_transform(train['clean_text']).toarray()
        X_text_test  = tfidf.transform(test['clean_text']).toarray()
        joblib.dump(tfidf, os.path.join(MODEL_DIR, 'tfidf.joblib'))

    # image features (optional)
    if args.use_images:
        print("Extracting image features (ResNet50)...")
        train_img_dir = os.path.join(IMAGE_DIR, 'train')
        test_img_dir  = os.path.join(IMAGE_DIR, 'test')
        train_paths = [os.path.join(train_img_dir, Path(x).name) if isinstance(x,str) and x.strip()!="" else "" for x in train['image_link'].fillna('')]
        test_paths  = [os.path.join(test_img_dir, Path(x).name) if isinstance(x,str) and x.strip()!="" else "" for x in test['image_link'].fillna('')]
        fe = ImageFeaturizer(device=args.device)
        X_img_train = fe.extract_batch(train_paths, os.path.join(IMAGE_DIR, 'feat_cache_train'))
        X_img_test  = fe.extract_batch(test_paths, os.path.join(IMAGE_DIR, 'feat_cache_test'))
        # scale image features
        img_scaler = StandardScaler()
        X_img_train = img_scaler.fit_transform(X_img_train)
        X_img_test  = img_scaler.transform(X_img_test)
        joblib.dump(img_scaler, os.path.join(MODEL_DIR, 'img_scaler.joblib'))
    else:
        print("Skipping images")
        X_img_train = np.zeros((len(train), args.zero_img_dim), dtype=np.float32)
        X_img_test  = np.zeros((len(test), args.zero_img_dim), dtype=np.float32)

    # numeric features
    num_feats = ['title_chars','title_words','title_digits','has_currency','quantity_feat','brand_te']
    X_num_train = train[num_feats].fillna(0).values.astype(np.float32)
    X_num_test  = test[num_feats].fillna(0).values.astype(np.float32)
    num_scaler = StandardScaler()
    X_num_train = num_scaler.fit_transform(X_num_train)
    X_num_test  = num_scaler.transform(X_num_test)
    joblib.dump(num_scaler, os.path.join(MODEL_DIR, 'num_scaler.joblib'))

    # combine all features
    X_text_train = np.array(X_text_train, dtype=np.float32)
    X_text_test  = np.array(X_text_test, dtype=np.float32)
    X_train = np.hstack([X_text_train, X_img_train, X_num_train])
    X_test  = np.hstack([X_text_test,  X_img_test,  X_num_test])
    print("Final shapes:", X_train.shape, X_test.shape)

    # CV training - KFold
    print("Starting CV training with", args.n_splits, "folds")
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    oof_preds = np.zeros(len(train))
    test_preds = np.zeros(len(test))
    fold_models = []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"Fold {fold+1}/{args.n_splits}")
        Xtr, Xval = X_train[tr_idx], X_train[val_idx]
        ytr, yval = y_log[tr_idx], y_log[val_idx]

        dtrain = lgb.Dataset(Xtr, label=ytr)
        dval   = lgb.Dataset(Xval, label=yval, reference=dtrain)

        params = {
            'objective':'regression',
            'boosting_type':'gbdt',
            'num_leaves': args.num_leaves,
            'learning_rate': args.learning_rate,
            'n_jobs': -1,
            'verbose': -1,
            'seed': args.seed + fold
        }

        #callbacks = [lgb.early_stopping(stopping_rounds=args.early_stopping_rounds)]
        # train
        gbm = lgb.train(params, dtrain, num_boost_round=args.num_boost_round,
                        valid_sets=[dtrain, dval], valid_names=['train','valid'])

        # predict
        val_pred_log = gbm.predict(Xval, num_iteration=gbm.best_iteration)
        oof_preds[val_idx] = val_pred_log
        test_pred_log = gbm.predict(X_test, num_iteration=gbm.best_iteration)
        test_preds += test_pred_log / args.n_splits

        # store model
        fold_models.append(gbm)
        joblib.dump(gbm, os.path.join(MODEL_DIR, f'lgb_fold{fold}.joblib'))

        # metrics on this fold
        val_pred = np.expm1(val_pred_log)
        yval_true = np.expm1(yval)
        print("Fold MAE:", mean_absolute_error(yval_true, val_pred), "Fold SMAPE:", smape(yval_true, val_pred))

    # overall CV metrics
    oof_pred = np.expm1(oof_preds)
    print("CV MAE:", mean_absolute_error(y, oof_pred))
    print("CV SMAPE:", smape(y, oof_pred))

    # final test predictions
    test_pred = np.expm1(test_preds)
    test_pred = np.maximum(test_pred, 0.01)

    out = pd.DataFrame({'sample_id': test['sample_id'], 'price': test_pred})
    out.to_csv(os.path.join(DATA_DIR, 'test_out.csv'), index=False)
    print("Saved submission:", os.path.join(DATA_DIR, 'test_out.csv'))

    # save artifacts
    joblib.dump({'fold_models':len(fold_models), 'brand_map_len':len(brand_map)}, os.path.join(MODEL_DIR, 'meta.joblib'))
    print("Done.")

# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='dataset')
    parser.add_argument('--image_dir', type=str, default='images')
    parser.add_argument('--model_dir', type=str, default='models')
    parser.add_argument('--text_method', type=str, choices=['tfidf','sbert'], default='sbert')
    parser.add_argument('--use_images', type=lambda x: (str(x).lower()=='true'), default=True)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--tfidf_max_features', type=int, default=5000)
    parser.add_argument('--zero_img_dim', type=int, default=2048)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--te_smoothing', type=float, default=10.0)
    parser.add_argument('--num_leaves', type=int, default=128)
    parser.add_argument('--learning_rate', type=float, default=0.03)
    parser.add_argument('--num_boost_round', type=int, default=2000)
    parser.add_argument('--early_stopping_rounds', type=int, default=50)
    args = parser.parse_args()
    main(args)
