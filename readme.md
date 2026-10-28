# Vision-Driven Simulation of Street-Market Vendor Dynamics

An undergraduate research study investigating how spatial pedestrian density estimation errors from a classical Computer Vision pipeline (`HOG + SVM`) propagate into an Agent-Based Model (ABM) of competing street vendors in NetLogo.

## System Architecture & Data Contract
- **Computer Vision Pipeline (`src/`)**: Detects pedestrian foot-points (`(x + w/2, y + h)`), bins them onto a $33 \times 33$ spatial grid matching the NetLogo world (`pxcor, pycor` $\in [-16, 16]$), applies $3 \times 3$ Gaussian smoothing ($\sigma = 1.0$), and exports normalized `[0, 100]` density maps.
- **Data Contract (`data/maps_csv/*.csv`)**: `pxcor,pycor,traffic_value` ($1,089$ rows).
- **Agent-Based Model (`abm/vendor_market_mvp.nlogo`)**: Autonomous vendor agents evaluate patch `base-traffic` against local competitor crowding within radius $r_{\text{comp}}$ ($U_i = \text{traffic} - \beta \cdot n_{\text{other}} + \epsilon_i$) and relocate when unprofitable. Spatial equilibrium is measured via the **Clark–Evans Nearest-Neighbor Index ($R$)**.

## Quick Start
```bash
pip install -r requirements.txt
python src/generate_synthetic.py