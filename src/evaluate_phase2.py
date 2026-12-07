"""Run from the repository root with both Phase 1 commits available locally."""
import json
import subprocess
from pathlib import Path
from types import ModuleType

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

DATA = Path("data/phase2/kitti")
OUT = Path("results/phase2")
REVISIONS = {"original": "b0561dd", "revised": "0074282"}


def pipeline(commit):
    module = ModuleType("pipeline_" + commit)
    source = subprocess.check_output(["git", "show", commit + ":src/cv_pipeline.py"])
    exec(compile(source, commit + "/cv_pipeline.py", "exec"), module.__dict__)
    return module


def overlap(a, b):
    x, y = np.maximum(a[:2], b[:2])
    r, s = np.minimum(a[2:], b[2:])
    area = max(0, r-x) * max(0, s-y)
    return area / (np.prod(np.subtract(a[2:], a[:2])) +
                   np.prod(np.subtract(b[2:], b[:2])) - area)


def match(boxes, truth):
    free = set(range(len(truth)))
    pairs = {}
    for i, box in enumerate(boxes):
        if free:
            j = max(sorted(free), key=lambda k: overlap(box, truth[k]))
            if overlap(box, truth[j]) >= 0.5:
                pairs[i] = j
                free.remove(j)
    return pairs


def regions(grid):
    mass = grid.reshape(3, 11, 3, 11).sum(axis=(1, 3))
    return mass / max(1, mass.sum())


def draw(ax, img, boxes, colors):
    ax.imshow(img[:, :, ::-1])
    for (x, y, r, b), color in zip(boxes, colors):
        ax.add_patch(Rectangle((x, y), r-x, b-y, fill=False, lw=1.2, ec=color))
    ax.axis("off")


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {k: pipeline(v) for k, v in REVISIONS.items()}
    rows, details = [], []
    photos = sorted(DATA.glob("*.png"))
    assert len(photos) == 10
    for path in photos:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        truth = [list(map(float, t[4:8])) for line in path.with_suffix(".txt").read_text().splitlines()
                 if (t := line.split())[0] == "Pedestrian"]
        refs = [(x, y, r-x, b-y) for x, y, r, b in truth]
        _, ref, _ = models["revised"].boxes_to_density_grid(refs, w, h)
        fig, axes = plt.subplots(3, 2, figsize=(10, 7), width_ratios=[3, 1], layout="constrained")
        draw(axes[0, 0], img, truth, ["cyan"]*len(truth))
        axes[0, 0].set_title(f"KITTI {path.stem}   |   {len(truth)} annotated pedestrians")
        maps = [ref]
        for idx, (name, model) in enumerate(models.items(), 1):
            work = cv2.resize(img, (990, 660)) if name == "original" else model.resize_for_hog(img)
            wh, ww = work.shape[:2]
            boxes, scores = model.detect_pedestrians_hog(work)
            _, grid, _ = model.boxes_to_density_grid(boxes, ww, wh)
            ordered = sorted(zip(scores, boxes), key=lambda v: (-v[0], v[1]))
            native = [[x*w/ww, y*h/wh, (x+bw)*w/ww, (y+bh)*h/wh] for _, (x,y,bw,bh) in ordered]
            pairs = match(native, truth)
            tp = len(pairs)
            agreement = np.minimum(regions(ref), regions(grid)).sum()
            if not ref.any() and not grid.any():
                agreement = 1.
            rows.append(dict(image=path.stem, detector=name, truth=len(truth), predicted=len(boxes),
                             tp=tp, fp=len(boxes)-tp, fn=len(truth)-tp, absolute_error=abs(len(boxes)-len(truth)),
                             region_overlap=agreement, nonzero_cells=int(np.count_nonzero(grid))))
            details.append(dict(image=path.stem, detector=name, truth=truth, predictions=native,
                                scores=[v[0] for v in ordered], matches=pairs))
            draw(axes[idx, 0], img, native, ["lime" if i in pairs else "magenta" for i in range(len(native))])
            axes[idx, 0].set_title(f"{name.capitalize()}   |   {tp} matched, {len(boxes)-tp} unmatched, {len(truth)-tp} missed")
            maps.append(grid)
        for ax, grid, title in zip(axes[:, 1], maps, ["Annotated feet", "Original traffic", "Revised traffic"]):
            ax.imshow(grid, cmap="magma", vmin=0, vmax=100, interpolation="nearest")
            for cut in [10.5, 21.5]:
                ax.axhline(cut, lw=.5, color="gray")
                ax.axvline(cut, lw=.5, color="gray")
            ax.set(xticks=[], yticks=[], title=title)
        fig.savefig(OUT / (path.stem+".png"), dpi=125)
        plt.close(fig)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"images.csv", index=False)
    (OUT/"matches.json").write_text(json.dumps(details, indent=2)+"\n")
    for name, df in frame.groupby("detector"):
        tp, fp, fn = df[["tp", "fp", "fn"]].sum()
        print(name, tp, fp, fn, "precision, recall, MAE, overlap:",
              tp/(tp+fp) if tp+fp else float("nan"), tp/(tp+fn),
              df.absolute_error.mean(), df.region_overlap.mean())


if __name__ == "__main__":
    main()
