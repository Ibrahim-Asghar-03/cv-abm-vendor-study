"""Rebuild the two KITTI inputs using the frozen Phase 2 procedure."""
from evaluate_phase2 import DATA, REVISIONS, pipeline
import cv2

def main():
    cv2.setNumThreads(1)
    model = pipeline(REVISIONS["revised"])
    photo = cv2.imread(str(DATA / "003002.png"))
    work = model.resize_for_hog(photo)
    boxes, _ = model.detect_pedestrians_hog(work)
    labels = []
    for line in (DATA / "003002.txt").read_text().splitlines():
        fields = line.split()
        if fields[0] == "Pedestrian":
            x, y, right, bottom = map(float, fields[4:8])
            labels.append((x, y, right-x, bottom-y))
    for name, image, rectangles in [("detector", work, boxes), ("feet", photo, labels)]:
        h, w = image.shape[:2]
        _, grid, _ = model.boxes_to_density_grid(rectangles, w, h)
        model.export_netlogo_csv(grid, f"data/maps_csv/003002_{name}.csv")

if __name__ == "__main__":
    main()
