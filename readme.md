# Vision-Driven Simulation of Street-Market Vendor Dynamics

An undergraduate research study investigating how spatial pedestrian density estimation errors from a classical Computer Vision pipeline (`HOG + SVM`) propagate into an Agent-Based Model (ABM) of competing street vendors in NetLogo.

## System Architecture & Data Contract
- **Computer Vision Pipeline (`src/`)**: Detects pedestrian foot-points (`(x + w/2, y + h)`), bins them onto a $33 \times 33$ spatial grid matching the NetLogo world (`pxcor, pycor` $\in [-16, 16]$), applies $3 \times 3$ Gaussian smoothing ($\sigma = 1.0$), and exports normalized `[0, 100]` density maps.
- **Data Contract (`data/maps_csv/*.csv`)**: `pxcor,pycor,traffic_value` ($1,089$ rows).
- **Planned NetLogo model**: Customers will respond to patch traffic and vendors will compete for customers. The planned spatial outcome is the Clark–Evans nearest-neighbor index.

## Quick Start
```bash
pip install -r requirements.txt
python src/generate_synthetic.py
python src/cv_pipeline.py data/raw_images/street1.jpg
```

## Phase 1 result

Run the commands from the repository root. The photo command writes `data/maps_csv/cv_hog_street1.csv` and `results/figures/cv_pipeline_street1.png`. The detector preserves the image aspect ratio, enlarges by up to 3× with a 2,400-pixel longest-edge cap, and scans with a four-pixel stride. The SVM score cutoff is 1.0. These settings were selected using street1, so this photograph is development data.

On street1 the original pipeline produced two boxes and 18 nonzero cells. The revised pipeline produced six boxes and 42 nonzero cells. Each red dot marks the bottom center of a box. The entire photograph maps onto the grid, with the top row at `pycor = 16`. Smoothing combines nearby detections. A traffic value of 100 marks the highest smoothed value within this photograph. The grid uses image coordinates and does not correct for perspective.

Two consecutive runs produced identical CSV and PNG files using Python 3.13.14, OpenCV 5.0.0, NumPy 2.4.4, pandas 3.0.2 and Matplotlib 3.10.9. The foreground pair on the left still has no boxes. Detection accuracy on independent photographs and downstream simulation results remain open.

## Phase 2 evaluation

The [Phase 2 report](docs/phase2.md) compares both frozen detectors on ten independently selected KITTI photographs, documents spatial errors and explains the choice of NetLogo input.

## Phase 3 vendor model

The [Phase 3 report](docs/phase3.md) includes the runnable NetLogo model, paired experiments, figures and reproduction instructions.
