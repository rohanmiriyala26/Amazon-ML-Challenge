"""
Smart Product Pricing Challenge 2025
------------------------------------
Text-Only Baseline Model
File: train_text_only.py
License: MIT (competition compliant)

This model ignores images and uses only textual features for price prediction.
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9 ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom[denom == 0] = 1e-6
    return np.mean(np.abs(y_true - y_pred) / denom) * 100


def train_text_only(data_dir='dataset', model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)

    print("Loading data...")
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))

    # Clean text
    train['clean_text'] = train['catalog_content'].apply(clean_text)
    test['clean_text'] = test['catalog_content'].apply(clean_text)

    # TF-IDF Features
    print("Extracting TF-IDF features...")
    tfidf = TfidfVectorizer(max_features=10000)
    X_train = tfidf.fit_transform(train['clean_text']).toarray()
    X_test = tfidf.transform(test['clean_text']).toarray()
    y_train = train['price'].values

    # Train/Validation Split
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

    print("Training LightGBM...")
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

    # Save Model and TF-IDF
    joblib.dump(model, os.path.join(model_dir, 'lgb_text_model.joblib'))
    joblib.dump(tfidf, os.path.join(model_dir, 'tfidf_text.joblib'))

    print("Predicting on test set...")
    preds = model.predict(X_test)
    preds = np.maximum(preds, 0.01)

    out = pd.DataFrame({'sample_id': test['sample_id'], 'price': preds})
    out.to_csv(os.path.join(data_dir, 'test_out.csv'), index=False)
    print("✅ Submission file saved as dataset/test_out.csv")


if __name__ == "__main__":
    train_text_only()
