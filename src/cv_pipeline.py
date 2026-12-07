"""
cv_pipeline.py
Real Computer Vision Pipeline:
Street Photo -> HOG + SVM Pedestrian Detection -> NMS -> 33x33 Foot-Point Grid Binning
-> 3x3 Gaussian Smoothing & 0-100 Normalization -> NetLogo CSV + Visual Diagnostic Figure.
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GRID_MIN = -16
GRID_MAX = 16
GRID_SIZE = 33
MAX_WORK_EDGE = 2400


def resize_for_hog(image):
    """Enlarge small pedestrians for the 64 x 128 HOG window without stretching them."""
    height, width = image.shape[:2]
    scale = min(3.0, MAX_WORK_EDGE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA)


def detect_pedestrians_hog(image_bgr: np.ndarray, conf_thresh: float = 1.0, nms_iou: float = 0.4):
    """Runs OpenCV's pretrained HOG + Linear SVM people detector with NMS."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    if image_bgr.shape[0] < 128 or image_bgr.shape[1] < 64:
        return [], []

    boxes, weights = hog.detectMultiScale(
        image_bgr,
        winStride=(4, 4),
        padding=(8, 8),
        scale=1.05,
    )

    if len(boxes) == 0:
        return [], []

    boxes_list = [[int(x), int(y), int(w), int(h)] for (x, y, w, h) in boxes]
    scores_list = [float(w[0]) if isinstance(w, (list, np.ndarray)) else float(w) for w in weights]

    # Resolve equal scores consistently across OpenCV worker schedules.
    candidates = sorted(zip(scores_list, boxes_list), key=lambda item: (-item[0], item[1]))
    scores_list, boxes_list = zip(*candidates)
    indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, score_threshold=conf_thresh, nms_threshold=nms_iou)
    if len(indices) == 0:
        return [], []

    kept_boxes = [boxes_list[i] for i in indices.flatten()]
    kept_scores = [scores_list[i] for i in indices.flatten()]
    return kept_boxes, kept_scores


def boxes_to_density_grid(boxes, width: int, height: int, roi_ymin_ratio: float = 0.0):
    """
    Maps bottom-center foot-points (x + w/2, y + h) of detected pedestrians
    onto the 33x33 NetLogo grid, smooths with 3x3 Gaussian, and normalizes to [0, 100].
    """
    raw_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    foot_points = []
    v_min = int(height * roi_ymin_ratio)

    for (x, y, w, h) in boxes:
        u = int(x + w / 2.0)
        v = min(height - 1, int(y + h - 1))  # Last pixel inside the box
        if v < v_min:
            continue
        foot_points.append((u, v))

        col = int(np.clip((u / width) * GRID_SIZE, 0, GRID_SIZE - 1))
        row = int(np.clip(((v - v_min) / (height - v_min)) * GRID_SIZE, 0, GRID_SIZE - 1))
        raw_grid[row, col] += 1.0

    # Step 5: 3x3 Gaussian smoothing + 0-100 normalization
    smoothed = cv2.GaussianBlur(raw_grid, (3, 3), sigmaX=1.0, borderType=cv2.BORDER_REFLECT)
    max_val = smoothed.max()
    if max_val > 0:
        norm_grid = np.round(100.0 * smoothed / max_val).astype(int)
    else:
        norm_grid = np.zeros_like(smoothed, dtype=int)

    return raw_grid, norm_grid, foot_points


def export_netlogo_csv(norm_grid: np.ndarray, out_csv_path: str) -> None:
    """Writes the 1089-row CSV matching NetLogo's (pxcor, pycor, traffic_value) contract."""
    rows = []
    for r_idx in range(GRID_SIZE):
        pycor = GRID_MAX - r_idx  # Top row (0) -> pycor = +16; Bottom row (32) -> pycor = -16
        for c_idx in range(GRID_SIZE):
            pxcor = GRID_MIN + c_idx  # Left col (0) -> pxcor = -16; Right col (32) -> pxcor = +16
            rows.append((pxcor, pycor, int(norm_grid[r_idx, c_idx])))

    df = pd.DataFrame(rows, columns=["pxcor", "pycor", "traffic_value"])
    assert len(df) == 1089 and df["traffic_value"].between(0, 100).all()
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df.to_csv(out_csv_path, index=False)
    print(f"[OK] Exported CV Density CSV ({len(df)} rows) -> {out_csv_path}")


def save_cv_diagnostic_figure(image_bgr, boxes, scores, foot_points, raw_grid, norm_grid, out_fig_path: str):
    """Saves a 3-panel figure: (1) HOG+SVM Detections, (2) Raw Bin Counts, (3) Normalized Density Map."""
    vis = cv2.cvtColor(image_bgr.copy(), cv2.COLOR_BGR2RGB)
    line_width = max(1, round(vis.shape[1] / 450))
    for x, y, w, h in boxes:
        cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), line_width)
    for (u, v) in foot_points:
        cv2.circle(vis, (u, v), 2 * line_width, (255, 0, 0), -1)

    extent = [GRID_MIN - 0.5, GRID_MAX + 0.5, GRID_MIN - 0.5, GRID_MAX + 0.5]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].imshow(vis)
    axes[0].set_title(f"1. HOG+SVM + NMS ({len(boxes)} detected)", fontweight="bold")
    axes[0].axis("off")

    im1 = axes[1].imshow(raw_grid, cmap="Blues", extent=extent)
    axes[1].set_title("2. Raw 33x33 Foot-Point Grid", fontweight="bold")
    axes[1].set_xlabel("pxcor")
    axes[1].set_ylabel("pycor")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(norm_grid, cmap="YlOrRd", vmin=0, vmax=100, extent=extent)
    axes[2].set_title("3. Relative detected density", fontweight="bold")
    axes[2].set_xlabel("pxcor")
    axes[2].set_ylabel("pycor")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="% of scene peak")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_fig_path), exist_ok=True)
    plt.savefig(out_fig_path, dpi=150)
    plt.close()
    print(f"[OK] Saved 3-panel CV pipeline figure -> {out_fig_path}")


def process_image(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    stem = os.path.splitext(os.path.basename(image_path))[0]
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    img_resized = resize_for_hog(img)

    boxes, scores = detect_pedestrians_hog(img_resized)
    height, width = img_resized.shape[:2]
    raw_grid, norm_grid, foot_points = boxes_to_density_grid(boxes, width, height)

    out_csv = f"data/maps_csv/cv_hog_{stem}.csv"
    out_fig = f"results/figures/cv_pipeline_{stem}.png"

    export_netlogo_csv(norm_grid, out_csv)
    save_cv_diagnostic_figure(img_resized, boxes, scores, foot_points, raw_grid, norm_grid, out_fig)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/cv_pipeline.py data/raw_images/your_street_photo.jpg")
    else:
        process_image(sys.argv[1])
