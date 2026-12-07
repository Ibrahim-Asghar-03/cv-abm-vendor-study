"""Verify BehaviorSpace endpoints and render the Phase 3 comparisons from repo root."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/phase3")
NAMES = {"synth_uniform": "Uniform", "synth_gaussian": "Dual Gaussian",
         "cv_hog_street1": "Street1 (development)", "003002_detector": "003002 detector",
         "003002_feet": "003002 annotated feet"}
runs = pd.read_csv(OUT / "runs.csv", skiprows=6).sort_values(["scene", "run-seed"])
assert set(runs.scene) == set(NAMES) and (runs["[step]"] == 300).all()
fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), layout="constrained", sharey=True)
for ax, (scene, label) in zip(axes, NAMES.items()):
    subset = runs[runs.scene == scene]
    assert subset["run-seed"].tolist() == list(range(301, 311))
    grid = pd.read_csv(f"data/maps_csv/{scene}.csv")
    for coord in ["pxcor", "pycor"]:
        moment = ((grid[coord] + 17) * grid.traffic_value).sum()
        assert (subset[f"sum [base-traffic * ({coord} + 17)] of patches"] == moment).all()
    field = grid.pivot(index="pycor", columns="pxcor", values="traffic_value")
    im = ax.imshow(field, origin="lower", extent=(-16.5,16.5,-16.5,16.5),
                   vmin=0, vmax=100, cmap="viridis", interpolation="nearest")
    for i, row in subset.iterrows():
        xy = np.array(re.findall(r"\[(-?\d+) (-?\d+)\]", row.sites), dtype=int)
        assert len(np.unique(xy, axis=0)) == 12 and abs(xy).max() <= 16
        dist = np.linalg.norm(xy[:,None] - xy, axis=2)
        np.fill_diagonal(dist, np.inf)
        assert np.isclose(dist.min(axis=1).mean() / (.5*np.sqrt(1089/12)), row["clark-evans"])
        runs.loc[i, "lower_right"] = ((xy[:,0] >= 6) & (xy[:,1] <= -6)).sum()
        if row["run-seed"] == 301:
            ax.scatter(*xy.T, s=30, facecolor="none", edgecolor="white", linewidth=1.2)
    ax.set(title=label, xlabel="Patch x", xticks=[-16,0,16], yticks=[-16,0,16])
axes[0].set_ylabel("Patch y")
fig.colorbar(im, ax=axes, shrink=.65, label="Traffic")
fig.suptitle("Final vendor locations (white circles) on imported traffic   |   seed 301")
fig.savefig(OUT / "locations.png", dpi=150)
metrics = ["clark-evans","moves","net-income","mean [base-traffic] of customers","lower_right"]
print(runs.groupby("scene")[metrics].mean().round(3).to_string())
wide = runs.pivot(index="run-seed", columns="scene", values=metrics)
diff = wide.xs("003002_detector", axis=1, level=1) - wide.xs("003002_feet", axis=1, level=1)
print(diff.agg(["mean","min","max"]).round(3))
print("Positive differences", (diff > 0).sum())
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for seed, row in wide["clark-evans"].iterrows():
    ax.plot(range(5), row[list(NAMES)], color="gray", alpha=.45, marker=".")
ax.plot(range(5), wide["clark-evans"][list(NAMES)].mean(), color="darkred", marker="o", label="Ten-seed mean")
ax.axhline(1, color="black", ls=":", lw=.8)
ax.set(xticks=range(5), xticklabels=["Uniform","Gaussian","Street1","Detector","Annotated feet"],
       ylabel="Clark–Evans index", title="Vendor spacing at tick 300   |   each gray line follows one seed")
ax.legend()
fig.savefig(OUT / "spacing.png", dpi=150)
