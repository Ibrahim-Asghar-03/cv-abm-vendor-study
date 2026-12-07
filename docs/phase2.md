# Phase 2 pedestrian detection and traffic placement

Use the **revised detector** to supply the experimental CV input to NetLogo. It gave fewer spurious detections, lower count error and correctly blank maps on both negative controls. Treat its output as a noisy scenario. Only one of 23 labeled pedestrians met the matching rule, and the original placed traffic better on average across the eight pedestrian-positive scenes. Neither pipeline supports interpreting a vendor hotspot as a validated real-world location.

## Independent evaluation

Ten labeled KITTI street photographs were selected by a fixed filename-and-label rule before running either detector. Eight contained pedestrians and two were negative controls. The KITTI training split supplies public reference boxes. We used no KITTI frames for training or tuning. The two historical configurations were evaluated unchanged. Street1 was used to select Phase 1 settings and appears only in the qualitative development review. [Source, credits, license and selection](../data/phase2/README.md)

| Frozen pipeline | Predictions | TP / FP / FN | Precision | Recall | Count MAE | Region overlap, all 10 | Region overlap, 8 positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, b0561dd | 17 | 0 / 17 / 23 | 0.0% | 0.0% | 2.0 | 35.7% | 32.1% |
| Revised, 0074282 | 9 | 1 / 8 / 22 | 11.1% | 4.3% | 1.4 | 40.7% | 25.9% |

**Detection scoring.** Include every KITTI Pedestrian box, including small, occluded and truncated instances. Other classes and DontCare regions supply no positive labels. Every unmatched prediction counts as a false positive, even in these regions. This study-specific rule measures agreement with the supplied pedestrian labels. Map boxes from each detector's working image to the native photograph using independent x and y scale factors. In descending SVM score order, assign each prediction to the available label with greatest intersection over union if IoU ≥ 0.50. Predictions break score ties by box coordinates and labels break IoU ties by file order. Use continuous box areas, one match per label. Precision and recall pool matches across images. Count MAE averages the absolute difference between predictions and labels per image.

**Traffic scoring.** Build a common reference from labeled box bottom centers using Phase 1's revised full-frame 33 × 33 mapping, smoothing and integer peak normalization. These are foot-location estimates, including for truncated boxes. Compare the actual output grids from each revision, retaining the original's top-10% crop and vertical remapping. This measures the effect of the whole pipeline on the same NetLogo world. Sum grid values within nine equal 11 × 11 regions, divide by total scene mass, then sum the smaller predicted and reference share in each region. Identical regional shares score 1, disjoint shares score 0. Both blank scores 1 and one blank scores 0. Average equally over images. The coarse regions allow small point errors but can hide misplaced patches within a region. A peak of 100 expresses relative intensity in a single frame. These photographs supply neither ground-plane calibration nor time-based footfall.

## What the figures show

Each KITTI figure shows source annotations in cyan, matched predictions in green and unmatched predictions in magenta. All maps run from black (0) to pale yellow (100), with the photo top at the map top. The grid lines mark the nine scoring regions.

- **001003, correct count in the wrong place.** The single pedestrian is small and in shade near parked cars. The revised detector puts its one box over sunlit pavement. Its count error is zero and its traffic overlap is zero. [Figure](../results/phase2/001003.png)
- **003002, partial recovery of a group.** The revised map picks up the central group, including one IoU match, but leaves the pedestrian beside the bicycles and the two large, bottom-truncated people on the right without traffic. Two central boxes fail the overlap rule despite falling near people. The original box encloses only the upper body of a foreground person, shifting the foot estimate upward. [Figure](../results/phase2/003002.png)
- **004000, empty-road control.** Two original boxes in the sky create traffic above the road. The revision correctly returns a blank map. In the other negative control, 000001, both pipelines return blank maps. [Figure](../results/phase2/004000.png)
- **007004, regional agreement can conceal an error.** One wide original box covers a close pair across the intersection. It matches neither individual, yet all traffic falls in the correct coarse region. The revised detector also boxes a roadside pole. It gets the total count right while splitting heat between the pair and the pole. [Figure](../results/phase2/007004.png)
- **Street1, development only.** The two people walking away side by side in the left foreground have visible feet and no revised boxes. Their positions around NetLogo x = −10 to −8, y = −10 receive no hotspot. The detection farther left is a different pedestrian. The adjacent silhouettes and long garments are possible contributors. The figure establishes the miss but cannot isolate its cause. The revised six-box heatmap therefore omits an occupied foreground area even in the scene used to choose its settings. [Development figure](../results/figures/cv_pipeline_street1.png)

On this positive-enriched sample the revision reduced unmatched boxes from 17 to eight. It recovered the central group better in 003002, but its average spatial agreement on positive scenes fell by about six percentage points. The two control scenes account for the reversal in the all-image comparison. This supports choosing the revision when avoiding invented traffic matters, with synthetic controls and a labeled-foot reference for checking downstream sensitivity. It does not establish a general spatial advantage. Use the existing revised street1 CSV as the illustrative real-photo input and keep its development status visible.

## Reproduction

From the repository root, use a full Git checkout containing both historical commits and a fresh Python 3.12 environment. The ten image/label pairs are included. No dataset download is needed.

```sh
python -m pip install -r requirements-phase2.txt
python src/evaluate_phase2.py
```

The evaluator loads each frozen detector and grid function directly from Git, limits OpenCV to one thread, prints pooled metrics, and regenerates one figure per frame, the [per-image scores](../results/phase2/images.csv) and [native-coordinate boxes, confidence scores and zero-based match indices](../results/phase2/matches.json). The comparison uses the same OpenCV 4.12 build for both revisions. Phase 1 recorded its street1 diagnostics with OpenCV 5.0.
