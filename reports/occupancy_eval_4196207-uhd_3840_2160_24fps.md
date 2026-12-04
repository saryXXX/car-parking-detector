# Occupancy evaluation

- Video: `4196207-uhd_3840_2160_24fps.mp4` · model `models/geotrax_yolov8s_1920.pt` · conf 0.25 · imgsz 640 · aerial
- Slot config: `configs/drone_parking_lot_auto.json`
- Labels: `data/gt/r2_occupancy.csv`

| mode | n | accuracy | precision | recall | F1 | count MAE | count bias | flips/slot/min | fps |
|---|---|---|---|---|---|---|---|---|---|
| rule | 2510 | 0.998 | 0.997 | 1.000 | 0.999 | 0.55 | +0.55 | 0.08 | 5.3 |

*count MAE / bias*: error on the number of occupied slots per labelled frame (bias > 0 = over-counting). *flips*: occupancy state changes per slot per minute (lower = steadier display).

- `rule` most-missed slots: 141 (FP 1, FN 0), 181 (FP 1, FN 0), 234 (FP 1, FN 0), 59 (FP 1, FN 0), 80 (FP 1, FN 0), 235 (FP 1, FN 0)

## By slot series (how the slot was made)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| ? | 235 | 0.998 | 1.000 |

## By slot size (oblique camera: small = far)

| group | slots | rule acc | rule recall |
|---|---|---|---|
| 1 small / far | 79 | 0.998 | 1.000 |
| 2 medium | 92 | 0.999 | 1.000 |
| 3 large / near | 64 | 0.996 | 1.000 |
