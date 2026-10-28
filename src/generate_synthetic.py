"""
generate_synthetic.py
Generates validated 33x33 synthetic pedestrian density CSV maps for NetLogo ABM testing.
Contract: pxcor (-16..16), pycor (-16..16), traffic_value (0..100 integer).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GRID_MIN = -16
GRID_MAX = 16
GRID_SIZE = 33  # -16 to 16 inclusive


def validate_and_save_csv(df: pd.DataFrame, out_path: str) -> None:
    """Enforces the strict Python-to-NetLogo CSV data contract."""
    assert len(df) == GRID_SIZE * GRID_SIZE, f"Expected 1089 rows, got {len(df)}"
    assert list(df.columns) == ["pxcor", "pycor", "traffic_value"], "Invalid columns"
    assert df["pxcor"].min() == GRID_MIN and df["pxcor"].max() == GRID_MAX
    assert df["pycor"].min() == GRID_MIN and df["pycor"].max() == GRID_MAX
    assert df["traffic_value"].isnull().sum() == 0, "NaN values detected"
    assert df["traffic_value"].between(0, 100).all(), "traffic_value out of [0, 100] range"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved validated map ({len(df)} rows) -> {out_path}")


def generate_uniform_map(base_value: int = 50) -> pd.DataFrame:
    """Generates a flat uniform baseline map."""
    rows = []
    for pycor in range(GRID_MAX, GRID_MIN - 1, -1):  # Top (16) to Bottom (-16)
        for pxcor in range(GRID_MIN, GRID_MAX + 1):  # Left (-16) to Right (16)
            rows.append((pxcor, pycor, int(base_value)))
    return pd.DataFrame(rows, columns=["pxcor", "pycor", "traffic_value"])


def generate_gaussian_hotspot_map(seed: int = 42) -> pd.DataFrame:
    """
    Generates a dual-hotspot synthetic street market density map:
      - Primary hotspot near (-6, 5) with sigma=4.0
      - Secondary hotspot near (7, -5) with sigma=3.5
      - Mild background foot traffic + reproducible noise
    """
    rng = np.random.default_rng(seed)
    rows = []
    raw_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)

    for r_idx, pycor in enumerate(range(GRID_MAX, GRID_MIN - 1, -1)):
        for c_idx, pxcor in enumerate(range(GRID_MIN, GRID_MAX + 1)):
            # Primary market entrance hotspot at (-6, 5)
            d1_sq = (pxcor - (-6)) ** 2 + (pycor - 5) ** 2
            peak1 = 1.0 * np.exp(-d1_sq / (2.0 * (4.0 ** 2)))

            # Secondary corner hotspot at (7, -5)
            d2_sq = (pxcor - 7) ** 2 + (pycor - (-5)) ** 2
            peak2 = 0.75 * np.exp(-d2_sq / (2.0 * (3.5 ** 2)))

            # Background ambient pedestrian activity
            noise = rng.uniform(0.0, 0.08)
            raw_grid[r_idx, c_idx] = peak1 + peak2 + noise

    # Min-Max normalize to [0, 100]
    min_v, max_v = raw_grid.min(), raw_grid.max()
    norm_grid = np.round(100.0 * (raw_grid - min_v) / (max_v - min_v)).astype(int)

    for r_idx, pycor in enumerate(range(GRID_MAX, GRID_MIN - 1, -1)):
        for c_idx, pxcor in enumerate(range(GRID_MIN, GRID_MAX + 1)):
            rows.append((pxcor, pycor, int(norm_grid[r_idx, c_idx])))

    return pd.DataFrame(rows, columns=["pxcor", "pycor", "traffic_value"])


def save_preview_plot(df_uniform: pd.DataFrame, df_gauss: pd.DataFrame, out_fig: str) -> None:
    """Saves a side-by-side heatmap verification plot for tomorrow's presentation."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    extent = [GRID_MIN - 0.5, GRID_MAX + 0.5, GRID_MIN - 0.5, GRID_MAX + 0.5]

    for ax, df, title in zip(
        axes,
        [df_uniform, df_gauss],
        ["Baseline 1: Synthetic Uniform (50)", "Baseline 2: Synthetic Dual-Gaussian Hotspots"],
    ):
        grid = df.pivot(index="pycor", columns="pxcor", values="traffic_value").sort_index(ascending=False)
        im = ax.imshow(grid.values, cmap="YlOrRd", vmin=0, vmax=100, extent=extent)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("pxcor (NetLogo X)")
        ax.set_ylabel("pycor (NetLogo Y)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="traffic_value (0-100)")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    plt.savefig(out_fig, dpi=150)
    plt.close()
    print(f"[OK] Saved verification heatmap -> {out_fig}")


if __name__ == "__main__":
    df_uni = generate_uniform_map(base_value=50)
    df_gau = generate_gaussian_hotspot_map(seed=42)

    validate_and_save_csv(df_uni, "data/maps_csv/synth_uniform.csv")
    validate_and_save_csv(df_gau, "data/maps_csv/synth_gaussian.csv")
    save_preview_plot(df_uni, df_gau, "results/figures/synthetic_maps_preview.png")