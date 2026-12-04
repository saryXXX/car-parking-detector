# Occupancy evaluation

- Video: `14292633_3840_2160_30fps.mp4` · model `yolov8n-seg.pt` · conf 0.25 · imgsz 1280 · oblique
- Slot config: `configs/commercial_parking_zones.json`
- Labels: `data/gt/r1_occupancy.csv`

| mode | n | accuracy | precision | recall | F1 | count MAE | count bias | flips/slot/min | fps |
|---|---|---|---|---|---|---|---|---|---|
| rule | 815 | 0.813 | 0.985 | 0.728 | 0.837 | 17.50 | -17.50 | 2.32 | 5.8 |

*count MAE / bias*: error on the number of occupied slots per labelled frame (bias > 0 = over-counting). *flips*: occupancy state changes per slot per minute (lower = steadier display).

- `rule` most-missed slots: 99 (FP 0, FN 7), 100 (FP 0, FN 7), 101 (FP 0, FN 7), 102 (FP 0, FN 7), 105 (FP 0, FN 7), 109 (FP 0, FN 7), 111 (FP 0, FN 7), 91 (FP 0, FN 6), 92 (FP 0, FN 6), 94 (FP 0, FN 6)

## By slot series (how the slot was made)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| A | 9 | 0.943 | 0.750 |
| B | 9 | 0.931 | 0.889 |
| C | 1 | 1.000 | 1.000 |
| M | 62 | 0.657 | 0.321 |
| P | 54 | 0.914 | 0.919 |

## By slot size (oblique camera: small = far)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| 1 small / far | 46 | 0.619 | 0.584 |
| 2 medium | 44 | 0.924 | 0.892 |
| 3 large / near | 45 | 0.947 | 0.891 |
