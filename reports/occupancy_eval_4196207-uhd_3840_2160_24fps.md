# Occupancy evaluation

- Video: `4196207-uhd_3840_2160_24fps.mp4` · model `models/geotrax_yolov8s_1920.pt` · conf 0.25 · imgsz 640 · aerial
- Slot config: `configs/drone_parking_lot_auto.json`
- Labels: `data/gt/r2_occupancy.csv`

| mode | n | accuracy | precision | recall | F1 | count MAE | count bias | flips/slot/min | fps |
|---|---|---|---|---|---|---|---|---|---|
| rule | 2510 | 0.998 | 0.997 | 1.000 | 0.999 | 0.55 | +0.55 | 0.08 | 5.6 |
| cnn | 2510 | 0.905 | 0.983 | 0.914 | 0.947 | 14.82 | -14.82 | 0.31 | 0.4 |
| fusion | 2510 | 0.937 | 0.997 | 0.935 | 0.965 | 13.27 | -13.27 | 0.31 | 0.7 |

*count MAE / bias*: error on the number of occupied slots per labelled frame (bias > 0 = over-counting). *flips*: occupancy state changes per slot per minute (lower = steadier display).

- `rule` most-missed slots: 141 (FP 1, FN 0), 181 (FP 1, FN 0), 234 (FP 1, FN 0), 59 (FP 1, FN 0), 80 (FP 1, FN 0), 235 (FP 1, FN 0)
- `cnn` most-missed slots: 7 (FP 0, FN 11), 20 (FP 0, FN 11), 27 (FP 0, FN 11), 30 (FP 0, FN 11), 47 (FP 0, FN 11), 52 (FP 0, FN 11), 55 (FP 0, FN 11), 66 (FP 0, FN 11), 75 (FP 0, FN 11), 78 (FP 0, FN 11)
- `fusion` most-missed slots: 7 (FP 0, FN 11), 30 (FP 0, FN 11), 47 (FP 0, FN 11), 66 (FP 0, FN 11), 75 (FP 0, FN 11), 78 (FP 0, FN 11), 139 (FP 0, FN 11), 151 (FP 0, FN 11), 190 (FP 0, FN 11), 193 (FP 0, FN 11)
