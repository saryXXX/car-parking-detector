# Occupancy evaluation

- Video: `14292633_3840_2160_30fps.mp4` · model `yolov8s-seg.pt` · conf 0.25 · imgsz 1280 · oblique
- Slot config: `configs/commercial_parking_zones.json`
- Labels: `data/gt/r1_occupancy.csv`

| mode | n | accuracy | precision | recall | F1 | count MAE | count bias | flips/slot/min | fps |
|---|---|---|---|---|---|---|---|---|---|
| rule | 815 | 0.833 | 0.983 | 0.759 | 0.857 | 15.25 | -15.25 | 1.63 | 5.7 |

*count MAE / bias*: error on the number of occupied slots per labelled frame (bias > 0 = over-counting). *flips*: occupancy state changes per slot per minute (lower = steadier display).

- `rule` most-missed slots: 92 (FP 0, FN 7), 95 (FP 0, FN 7), 98 (FP 0, FN 7), 99 (FP 0, FN 7), 100 (FP 0, FN 7), 101 (FP 0, FN 7), 102 (FP 0, FN 7), 103 (FP 0, FN 7), 105 (FP 0, FN 7), 111 (FP 0, FN 7)

## By slot series (how the slot was made)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| A | 9 | 0.943 | 0.750 |
| B | 9 | 0.931 | 0.889 |
| C | 1 | 1.000 | 1.000 |
| M | 62 | 0.678 | 0.369 |
| P | 54 | 0.940 | 0.946 |

## By slot size (oblique camera: small = far)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| 1 small / far | 46 | 0.663 | 0.633 |
| 2 medium | 44 | 0.937 | 0.911 |
| 3 large / near | 45 | 0.943 | 0.891 |
