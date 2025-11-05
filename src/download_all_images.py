import os
import pandas as pd
import time
import requests
from tqdm import tqdm
from pathlib import Path

def robust_download(url, save_folder, retries=3, delay=2):
    if not isinstance(url, str) or url.strip() == "":
        return
    filename = Path(url).name
    save_path = os.path.join(save_folder, filename)
    if os.path.exists(save_path):
        return  # skip existing
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                with open(save_path, "wb") as f:
                    f.write(response.content)
                return
        except Exception:
            pass
        time.sleep(delay)
    print(f"⚠️ Skipped: {url}")

def download_images_serial(csv_path, out_folder):
    os.makedirs(out_folder, exist_ok=True)
    df = pd.read_csv(csv_path)
    links = df["image_link"].dropna().tolist()
    print(f"Starting download of {len(links)} images to {out_folder}")
    for url in tqdm(links):
        robust_download(url, out_folder)
    print("✅ All possible images downloaded.")

download_images_serial("dataset/train.csv", "images/train")
download_images_serial("dataset/test.csv", "images/test")
