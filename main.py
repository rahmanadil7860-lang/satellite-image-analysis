import os
import re
import cv2
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from skimage.transform import resize
from datetime import datetime
import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def parse_date_from_filename(fname):
    base = os.path.basename(fname)
    m = re.search(r'(\d{4}-\d{2}-\d{2})', base)
    if m:
        return datetime.strptime(m.group(1), "%Y-%m-%d").date()
    m = re.search(r'(\d{8})', base)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d").date()
    return None

def load_image_rgb(path, target_size=(512,512)):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Couldn't read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if target_size is not None:
        img = resize(img, target_size, preserve_range=True).astype(np.uint8)
    return img

def vegetation_index_rgb(img):
    R = img[...,0].astype(float)
    G = img[...,1].astype(float)
    eps = 1e-6
    vi = (G - R) / (G + R + eps)
    vi_min = vi.min()
    vi_max = vi.max()
    vi_norm = (vi - vi_min) / (vi_max - vi_min + eps)
    return vi, vi_norm

def cluster_image(img, n_clusters=4, sample_rate=2):
    vi, vi_norm = vegetation_index_rgb(img)
    H,W,_ = img.shape
    feats = np.dstack([img.astype(float)/255.0, vi_norm[...,None]])
    X = feats.reshape(-1,4)
    X_sample = X[::sample_rate]
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    kmeans.fit(X_sample)
    labels = kmeans.predict(X)
    cluster_map = labels.reshape(H,W)
    return cluster_map

def save_cluster_viz(cluster_map, outpath):
    n = int(cluster_map.max() + 1)
    cmap = plt.get_cmap('tab10', n)
    H,W = cluster_map.shape
    vis = np.zeros((H,W,3), dtype=np.uint8)
    for i in range(n):
        color = (np.array(cmap(i)[:3]) * 255).astype(np.uint8)
        vis[cluster_map==i] = color
    plt.imsave(outpath, vis)

def save_vi_map(vi_norm, outpath):
    plt.imsave(outpath, vi_norm, cmap='Greens')

def change_detection(vi_old_norm, vi_new_norm, threshold=0.15):
    diff = vi_old_norm - vi_new_norm
    change_mask = diff > threshold
    return change_mask, diff

def compute_area_metrics(cluster_map, vi_norm, veg_cluster_threshold=0.45):
    H,W = cluster_map.shape
    total = H*W
    veg_pixels = (vi_norm > veg_cluster_threshold).sum()
    veg_percent = veg_pixels / total * 100
    counts = np.bincount(cluster_map.flatten(), minlength=cluster_map.max()+1)
    distr = counts / total * 100
    return {'veg_percent': veg_percent, 'cluster_distribution': distr.tolist()}

def gather_images(folder, patterns=('*.png','*.jpg','*.jpeg','*.tif','*.tiff')):
    files = []
    for p in patterns:
        files += glob.glob(os.path.join(folder, p))
    dated = []
    for f in files:
        d = parse_date_from_filename(f)
        if d is None:
            logging.warning(f"Couldn't parse date from {os.path.basename(f)}; skipping.")
            continue
        dated.append((d,f))
    dated.sort(key=lambda x: x[0])
    return dated

def main():
    parser = argparse.ArgumentParser(description="Simple Satellite Image Analysis")
    parser.add_argument("folder", help="Folder containing dated images (YYYY-MM-DD or YYYYMMDD in filename)")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.12)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    folder = args.folder
    if not os.path.isdir(folder):
        logging.error("Folder not found: %s", folder)
        sys.exit(1)

    out_dir = os.path.join(folder, "output")
    os.makedirs(out_dir, exist_ok=True)

    dated = gather_images(folder)
    if not dated:
        logging.error("No dated images found.")
        sys.exit(1)

    processed = {}
    metrics_rows = []

    logging.info("Found %d dated images. Processing...", len(dated))
    for date, path in dated:
        logging.info("Processing %s (%s)", os.path.basename(path), date)
        img = load_image_rgb(path, target_size=(args.size, args.size))
        vi, vi_norm = vegetation_index_rgb(img)
        cluster_map = cluster_image(img, n_clusters=args.clusters, sample_rate=2)
        base = date.isoformat()
        save_cluster_viz(cluster_map, os.path.join(out_dir, f"{base}_clusters.png"))
        save_vi_map(vi_norm, os.path.join(out_dir, f"{base}_vi.png"))
        metrics = compute_area_metrics(cluster_map, vi_norm)
        row = {'date': base, 'veg_percent': metrics['veg_percent']}
        for i,pct in enumerate(metrics['cluster_distribution']):
            row[f'cluster_{i}_pct'] = pct
        metrics_rows.append(row)
        processed[date] = {'vi_norm': vi_norm, 'cluster_map': cluster_map}

    df = pd.DataFrame(metrics_rows).sort_values('date')
    metrics_csv = os.path.join(out_dir, "metrics.csv")
    df.to_csv(metrics_csv, index=False)

    if len(dated) >= 2:
        d1, _ = dated[-2]
        d2, _ = dated[-1]
        vi1 = processed[d1]['vi_norm']
        vi2 = processed[d2]['vi_norm']
        change_mask, diff = change_detection(vi1, vi2, threshold=args.threshold)
        plt.imsave(os.path.join(out_dir, f"change_{d1.isoformat()}_to_{d2.isoformat()}.png"), change_mask, cmap='gray')
        plt.imsave(os.path.join(out_dir, f"change_diff_{d1.isoformat()}_to_{d2.isoformat()}.png"), diff, cmap='RdYlGn')

    if len(df) >= 3:
        df2 = df.copy()
        df2['date_obj'] = pd.to_datetime(df2['date'])
        df2['days'] = (df2['date_obj'] - df2['date_obj'].min()).dt.days
        X = df2[['days']].values
        y = df2['veg_percent'].values
        model = LinearRegression()
        model.fit(X, y)
        last_day = df2['days'].max()
        future_days = np.arange(last_day+7, last_day+7*9, 7)
        Xpred = future_days.reshape(-1,1)
        ypred = model.predict(Xpred)
        pred_df = pd.DataFrame({'days_from_start': future_days, 'pred_veg_percent': ypred})
        pred_csv = os.path.join(out_dir, "predictions.csv")
        pred_df.to_csv(pred_csv, index=False)

        plt.figure(figsize=(8,5))
        plt.scatter(df2['date_obj'], y)
        xr = np.linspace(df2['days'].min(), future_days.max(), 100).reshape(-1,1)
        yr = model.predict(xr)
        dates_xr = [df2['date_obj'].min() + pd.Timedelta(days=int(d)) for d in xr.flatten()]
        plt.plot(dates_xr, yr)
        future_dates = [df2['date_obj'].min() + pd.Timedelta(days=int(d)) for d in future_days]
        plt.scatter(future_dates, ypred, marker='x')
        plt.xlabel('Date')
        plt.ylabel('Vegetation %')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "trend_plot.png"))

    logging.info("Processing complete. Check the output folder: %s", out_dir)

if __name__ == "__main__":
    main()
