# Phase 3 vendor competition under five traffic maps

Across ten paired seeds, changing the uniform field to two Gaussian hotspots reduced mean final vendor spacing from 1.156 to 0.687 on the Clark–Evans scale. Replacing annotated feet with revised detections for KITTI 003002 increased mean spacing from 0.694 to 0.938. The direction reversed in three of the ten KITTI pairs. Where vendors ended up also changed within the frame.

## Results at tick 300

Each entry is the mean of ten runs. Profit and moves accumulate over the entire run. Customer traffic is the mean imported patch value beneath the 120 customers at the endpoint. The last column counts final vendors in the lower-right 11 × 11 region (x ≥ 6, y ≤ −6).

| Fixed map | Clark–Evans R | Moves | Total net profit | Customer traffic | Lower-right vendors |
|---|---:|---:|---:|---:|---:|
| Uniform | 1.156 | 55.8 | 4694.2 | 50.00 | 1.0 |
| Dual Gaussian | 0.687 | 33.7 | 8849.3 | 38.74 | 0.9 |
| Street1, development | 0.633 | 48.3 | 8250.4 | 21.67 | 0.8 |
| 003002 revised detector | 0.938 | 55.0 | 6717.4 | 12.23 | 0.8 |
| 003002 annotated feet | 0.694 | 50.7 | 8746.4 | 20.03 | 2.6 |

The Gaussian hotspots supported closer vendor spacing, more sales at the same cost, and fewer relocations than the uniform control on average. On street1, simulated vendors also ended close together. Street1 was used to develop the detector and misses an occupied foreground area. Its output illustrates how this model behaves on that particular input.

For 003002 the detector produced three boxes for seven labeled pedestrians, with one IoU match. It recovered some central traffic and missed the two large truncated people on the right. With the detector input, final lower-right occupancy fell by an average of 1.8 vendors (paired differences −4 to 0). Total profit fell by 2029 on average and was lower in nine pairs. Relocations increased by 4.3 on average, with paired differences from −17 to +16. Spacing differences ranged from −0.119 to +0.712. The paired comparison establishes sensitivity to the choice of map in this frame. Multiple boxes and their relative intensities changed together, so it cannot isolate the effect of a single miss. The annotations estimate feet in a static, uncalibrated image. Neither vendor locations nor sales have field observations for validation. [Phase 2 evidence](phase2.md)

![Final vendor locations on five traffic fields for the first seed](../results/phase3/locations.png)

![All ten paired spacing trajectories across the five scenarios](../results/phase3/spacing.png)

## Model and boundaries

The 33 × 33 world has unit square patches with integer centers from −16 to +16. The model reads the named coordinates in the CSV, rejects repeated cells and requires 1089 records. Photo top-left maps to (−16,+16). Both axes have closed boundaries. Customers start independently on uniform random patches and 12 vendors start on distinct uniformly sampled patches. The population sizes, service radius, cost, decision interval and run length are illustrative choices.

Each tick each customer proposes a move one patch north, south, east or west with equal probability. A proposal outside the world leaves the customer in place. An interior proposal from traffic a to b succeeds with probability min(1,(1+b)/(1+a)). The offset allows customers to move through zero-traffic areas. Uniform traffic gives an unbiased walk. Higher traffic increases residence time. These rules use image-plane distances and allow movement across every patch.

After moving, a customer buys one unit from the nearest vendor within Euclidean distance 3, with random tie-breaking. An out-of-range customer makes no purchase. Every vendor pays 2 units per tick. Every 10 ticks, after sales, each vendor with negative ten-tick net profit samples one customer uniformly and moves to that customer's patch if vacant. Vendors decide in random sequence, so earlier moves can occupy candidate sites. Zero-profit vendors stay. All profit windows then reset. There is no entry, exit or relocation fee.

R divides the mean distance from each vendor to its nearest other vendor by 0.5 × sqrt(1089/12), the continuous planar Poisson reference. R below one indicates shorter spacing than this reference. Finite edges and distinct lattice sites affect this uncorrected descriptive statistic. The uniform runs supply a model-specific baseline. Tick 300 is a fixed observation horizon, with no equilibrium assumption.

## Reproduction and checks

Start in the repository root with NetLogo 7.0.4. All five input CSVs are included. In the GUI open [the model](../abm/market.nlogox), click Setup and Go for the default Gaussian scene, or run the embedded BehaviorSpace experiment `paired-maps`. To select a single scenario, enter `set scene "003002_feet" set run-seed 301 setup` in the observer command center. Vendors are red and customers white.

The Windows PowerShell commands below use the Java runtime shipped with NetLogo. Set the installation path for your machine. BehaviorSpace runs every map with seeds 301 through 310 inclusive. A seed resets the generator before agent placement, pairing initial conditions across maps. Subsequent random decisions can diverge as agent interactions change.

```powershell
$nl='C:/Program Files/NetLogo 7.0.4'
& "$nl/runtime/bin/java.exe" "-Dnetlogo.extensions.dir=$nl/extensions" '-Djava.awt.headless=true' -cp "$nl/app/netlogo-7.0.4.jar" org.nlogo.headless.Main --model abm/market.nlogox --experiment paired-maps --threads 2 --table results/phase3/runs.csv
```

For the figures and verification use Python 3.12 and the Phase 2 dependencies. To regenerate the two KITTI CSVs, use a checkout with commit 0074282 in its history. The map script uses that commit's detector on its resized working image and its grid builder on native-coordinate KITTI Pedestrian labels. Both grids use the same smoothing and per-frame peak normalization. The other three CSVs are the existing Phase 2 baseline inputs.

```sh
python -m pip install -r requirements-phase2.txt
python src/phase3_maps.py
python src/report_phase3.py
```

The [run table](../results/phase3/runs.csv) contains the complete endpoints and vendor coordinates. The report script checks all scene/seed pairs, the 300-tick horizon, coordinate bounds, occupancy and both coordinate-weighted traffic sums against each CSV. The asymmetric photo maps make flips visible to these checks. It independently recalculates R from all 50 final coordinate lists. A second NetLogo execution reproduced every data row after sorting by run, excluding the BehaviorSpace timestamp.
